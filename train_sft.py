"""Stage 3 Supervised Fine-Tuning (SFT) with Qwen 3.6 ChatML, assistant-only masking, and packing.

Features:
  - Qwen 3.6 ChatML formatting (`<|im_start|>role\ncontent<|im_end|>\n`).
  - Strict assistant-only loss masking (system, user, headers, and separators masked to -100).
  - Sequence packing into fixed-length blocks with zero wasted padding.
  - Supports local JSONL (messages / ShareGPT / prompt-response) and HF datasets (SmolTalk / Tulu-3).
  - Supports AdamW or Muon+AdamW, cosine/WSD LR schedule, --resume auto, and backup hooks.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import pickle
import queue
import random
import threading
import time
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import torch

from config import (
    ModelConfig,
    QWEN_EOT_TOKEN_ID,
    QWEN_IM_END_TOKEN_ID,
    QWEN_IM_START_TOKEN_ID,
    get_preset_config,
)
from data import CUDAStreamPrefetcher
from fp8_utils import apply_fp8_training, recommend_fp8_recipe, refresh_fp8_weights
from model import (
    ModelOutput,
    build_model,
    convert_state_dict_to_unfused,
    count_parameters,
    resolve_loop_range,
)
from optim import build_optimizer, load_optimizer_state_compat, resolve_fp8_ce_flag
from tokenizer_utils import load_qwen_tokenizer
from train import (
    backup_checkpoint,
    find_resume_checkpoint,
    get_lr_multiplier,
    link_or_copy_checkpoint,
    resolve_fp8_dw_mode,
    rotate_step_checkpoints,
    save_checkpoint,
    set_seed,
    unwrap_model,
)


_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "tool": "tool",
}


def _safe_str(val: Any) -> str:
    return "" if val is None else str(val)


def normalize_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    """Convert common SFT schemas (OpenAI messages, ShareGPT, prompt/response) to role/content list."""
    if not isinstance(record, dict):
        return []
    if "messages" in record and isinstance(record["messages"], list):
        out = []
        for m in record["messages"]:
            if not isinstance(m, dict):
                continue
            raw_role = _safe_str(m.get("role", "")).strip().lower().replace("\n", " ")
            role = _ROLE_MAP.get(raw_role, raw_role)
            content = _safe_str(m.get("content"))
            if role:
                out.append({"role": role, "content": content})
        return out

    if "conversations" in record and isinstance(record["conversations"], list):
        out = []
        for m in record["conversations"]:
            if not isinstance(m, dict):
                continue
            raw_role = _safe_str(m.get("from", m.get("role", ""))).strip().lower().replace("\n", " ")
            role = _ROLE_MAP.get(raw_role, raw_role)
            raw_c = m.get("value") if "value" in m else m.get("content")
            content = _safe_str(raw_c)
            if role:
                out.append({"role": role, "content": content})
        return out

    if "prompt" in record and "response" in record:
        return [
            {"role": "user", "content": _safe_str(record["prompt"])},
            {"role": "assistant", "content": _safe_str(record["response"])},
        ]
    if "instruction" in record and "output" in record:
        inp = _safe_str(record.get("input")).strip()
        instr = _safe_str(record["instruction"])
        user_text = f"{instr}\n\n{inp}" if inp else instr
        return [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": _safe_str(record["output"])},
        ]
    return []


def _resolve_special_id(tokenizer, token_str: str, default_id: int) -> int:
    tid = tokenizer.convert_tokens_to_ids(token_str)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
        return int(tid)
    return int(default_id)


def format_chatml_with_mask(
    messages: list[dict[str, str]],
    tokenizer,
    im_start_id: Optional[int] = None,
    im_end_id: Optional[int] = None,
    newline_ids: Optional[list[int]] = None,
    role_header_cache: Optional[dict[str, list[int]]] = None,
    assistant_only: bool = True,
    supervise_last_assistant_only: bool = False,
) -> tuple[list[int], list[bool]]:
    """Tokenize a multi-turn conversation in Qwen ChatML with assistant-only loss mask.

    Format per turn:
      <|im_start|>{role}\n{content}<|im_end|>\n

    Returns:
      (token_ids, loss_mask) of identical length. When `assistant_only=True` (default),
      loss_mask[i] is True ONLY for tokens belonging to assistant content and the
      assistant turn's closing <|im_end|>. When `assistant_only=False`, all non-padding
      conversation tokens are supervised.

    When `supervise_last_assistant_only=True` (and `assistant_only=True`), only the
    FINAL assistant turn is supervised; earlier assistant turns (e.g. unverified
    multi-turn RFT history) are masked to -100 like user turns.
    """
    if im_start_id is None:
        im_start_id = _resolve_special_id(tokenizer, "<|im_start|>", QWEN_IM_START_TOKEN_ID)
    if im_end_id is None:
        im_end_id = _resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID)

    if newline_ids is None:
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)

    last_assistant_idx = -1
    if supervise_last_assistant_only and assistant_only:
        for i, m in enumerate(messages):
            if str(m.get("role", "")).strip().lower() == "assistant":
                last_assistant_idx = i

    token_ids: list[int] = []
    loss_mask: list[bool] = []

    for msg_idx, msg in enumerate(messages):
        role = msg["role"].strip().lower().replace("\n", " ")
        content = msg["content"]
        is_assistant = role == "assistant"
        supervise_turn = is_assistant if assistant_only else True
        if supervise_last_assistant_only and assistant_only and is_assistant and msg_idx != last_assistant_idx:
            # Unverified history assistant turn: never supervise it.
            supervise_turn = False

        content_ids = tokenizer.encode(content, add_special_tokens=False)
        # Prevent special-token injection inside content from terminating turns mid-message.
        if im_start_id in content_ids or im_end_id in content_ids:
            content_ids = [t for t in content_ids if t != im_start_id and t != im_end_id]
        if is_assistant and not content_ids:
            continue

        if role_header_cache is not None:
            header_ids = role_header_cache.get(role)
            if header_ids is None:
                header_ids = [im_start_id] + tokenizer.encode(
                    f"{role}\n", add_special_tokens=False
                )
                role_header_cache[role] = header_ids
        else:
            header_ids = [im_start_id] + tokenizer.encode(f"{role}\n", add_special_tokens=False)

        token_ids.extend(header_ids)
        loss_mask.extend([not assistant_only] * len(header_ids))

        token_ids.extend(content_ids)
        loss_mask.extend([supervise_turn] * len(content_ids))

        token_ids.append(im_end_id)
        loss_mask.append(supervise_turn)

        if newline_ids:
            token_ids.extend(newline_ids)
            loss_mask.extend([not assistant_only] * len(newline_ids))

    return token_ids, loss_mask


def _truncate_sft_conversation(
    ids: list[int],
    mask: list[bool],
    chunk_len: int,
    im_start_id: int = QWEN_IM_START_TOKEN_ID,
    im_end_id: Optional[int] = None,
    newline_ids: Optional[list[int]] = None,
    first_turn_role: Optional[str] = None,
    flat_sequence: bool = False,
) -> tuple[list[int], list[bool]]:
    """Truncate one over-long conversation to <= chunk_len tokens on TURN boundaries.

    P1-9/P0-1/P1-5: the splice must never drop the assistant header, never
    splice supervised tokens onto an unrelated earlier turn, and never emit a
    userless `[assistant]` turn when a predecessor turn exists. Rules:
      - every kept segment starts at a turn boundary (an `<|im_start|>` token or
        the conversation start), so an assistant header is never dropped and no
        kept segment begins mid-turn;
      - leading context is retained CONTIGUOUSLY BACKWARDS from the turn
        immediately preceding the first supervised turn (t0 - 1), so the
        supervised answer always keeps its own question turn whenever any
        earlier context is kept (never old_user without new_user);
      - the opening turn 0 is pinned across a gap ONLY when it is a system turn
        (`first_turn_role == "system"`); a non-system turn 0 is never spliced
        ahead of a later turn (P1-5);
      - when the immediate predecessor turn does not fit whole, it is truncated
        into the remaining budget keeping its header (`<|im_start|>role\n`), a
        tail window of its content, and its closing (`<|im_end|>` + newline);
        when even that cannot fit, the record is SKIPPED (empty lists) instead
        of emitting a userless assistant turn (P1-5);
      - a single oversized supervised turn is truncated as its full header plus
        a trailing window of its own content, with the immediate predecessor
        (whole or truncated) reserved ahead of it.

    Returns (ids, mask); empty lists when no supervised target survives or the
    record must be skipped.
    """
    if len(ids) <= chunk_len:
        return ids, mask
    if not any(mask[1:]):
        return [], []
    # Flat non-ChatML sequences (raw_text / MC replay) have no turn headers:
    # keep a pure tail window instead of treating ids[0] as a header token and
    # splicing it ahead of the tail. Callers pass flat_sequence=True for raw
    # records; the heuristic also catches direct raw_text-style calls.
    is_flat = bool(flat_sequence) or (
        not any(tok == im_start_id for tok in ids)
        and not mask[0]
        and all(mask[mask.index(True, 1):])
    )
    if is_flat:
        start = max(0, len(ids) - int(chunk_len))
        out_ids = list(ids[start:])
        out_mask = list(mask[start:])
        if out_mask and out_mask[0]:
            out_mask[0] = False
        return out_ids, out_mask
    first_sup = mask.index(True, 1)
    last_sup = len(mask) - 1 - mask[::-1].index(True)
    # Turn boundaries: every <|im_start|> opens a new turn.
    bounds = [i for i, tok in enumerate(ids) if tok == im_start_id]
    if not bounds or bounds[0] > 0:
        bounds.insert(0, 0)
    bounds.append(len(ids))
    # Turn containing the first supervised token.
    t0 = 0
    for i in range(len(bounds) - 1):
        if bounds[i] <= first_sup < bounds[i + 1]:
            t0 = i
            break
    seg_start = bounds[t0]
    header_len = first_sup - seg_start  # header tokens ahead of the first supervised token
    suffix_len = len(ids) - seg_start

    def _turn_len(i: int) -> int:
        return bounds[i + 1] - bounds[i]

    ie_id = QWEN_IM_END_TOKEN_ID if im_end_id is None else int(im_end_id)
    nl_ids = set(newline_ids) if newline_ids else set()

    def _is_system_turn0() -> bool:
        # P1-5: only a genuine system turn may be pinned across a context gap.
        return first_turn_role is not None and str(first_turn_role).strip().lower() == "system"

    def _turn_header_len(s: int, e: int) -> int:
        """Header tokens of turn [s, e): `<|im_start|>` + role (+ newline)."""
        # Infer the role-terminating newline from the turn's own closing
        # structure when newline_ids was not provided (ChatML turns end with
        # `<|im_end|>` + newline).
        nl_probe = nl_ids
        if not nl_probe and e - s >= 2 and ids[e - 2] == ie_id:
            nl_probe = {ids[e - 1]}
        # P2-3: search the whole header, not just s+1..s+8; long/multi-token role
        # headers (fuzz char-level encodings) can push the newline past 8 tokens.
        # Never scan past the turn's closing <|im_end|> (a trailing newline after
        # the closing token is not part of the header).
        header_limit = e
        for p in range(s + 1, e):
            if ids[p] == ie_id:
                header_limit = p
                break
        for p in range(s + 1, header_limit):
            if ids[p] in nl_probe:
                return p + 1 - s
        # No role-terminating newline in the turn (synthetic encodings):
        # im_start + the first role token.
        return min(2, e - s)

    def _turn_closing_start(s: int, e: int) -> Optional[int]:
        """Start index of the turn's closing run (its last `<|im_end|>` plus any
        trailing newline tokens). Works with or without newline_ids."""
        p = e - 1
        while p >= s and ids[p] != ie_id:
            p -= 1
        if p < s:
            return None  # no im_end token in this turn
        return p

    def _predecessor_tokens(budget: int) -> Optional[tuple[list[int], list[bool]]]:
        """Tokens for the immediate predecessor turn t0-1 within `budget`.

        Whole turn when it fits; otherwise a truncated turn keeping the header,
        a tail window of the content, and the closing. Returns None when the
        predecessor cannot be represented at all (caller must SKIP the record).
        """
        s, e = bounds[t0 - 1], bounds[t0]
        if e - s <= budget:
            return list(ids[s:e]), list(mask[s:e])
        h = _turn_header_len(s, e)
        c_start = _turn_closing_start(s, e)
        if c_start is None:
            return None
        c = e - c_start
        content_start = s + h
        if c_start < content_start:
            return None  # degenerate turn: no content between header and closing
        if budget < h + c + 1:
            return None  # cannot fit header + >=1 content token + closing
        keep_content = budget - h - c
        content_tail_start = max(content_start, c_start - keep_content)
        out_ids = (
            list(ids[s : s + h])
            + list(ids[content_tail_start:c_start])
            + list(ids[c_start:e])
        )
        out_mask = (
            list(mask[s : s + h])
            + list(mask[content_tail_start:c_start])
            + list(mask[c_start:e])
        )
        return out_ids, out_mask

    def _context_tokens(budget: int) -> Optional[tuple[list[int], list[bool]]]:
        """Leading context ahead of the supervised core.

        Returns None when the record must be SKIPPED (the immediate predecessor
        turn cannot be represented in the remaining budget). Otherwise the
        (ids, mask) of the context: a contiguous backwards run of whole turns
        ending at t0 - 1, plus turn 0 when it is a system turn and fits.
        """
        if t0 == 0:
            return [], []
        if budget <= 0:
            return None
        remaining = budget
        j = t0 - 1
        while j >= 0 and _turn_len(j) <= remaining:
            remaining -= _turn_len(j)
            j -= 1
        run_start = j + 1
        if run_start > t0 - 1:
            # The immediate predecessor does not fit whole: truncate it into
            # the full budget, or skip the record when even that is impossible.
            return _predecessor_tokens(budget)
        out_ids: list[int] = []
        out_mask: list[bool] = []
        if run_start > 0 and _is_system_turn0() and _turn_len(0) <= remaining:
            out_ids.extend(ids[0 : bounds[1]])
            out_mask.extend(mask[0 : bounds[1]])
        out_ids.extend(ids[bounds[run_start] : bounds[t0]])
        out_mask.extend(mask[bounds[run_start] : bounds[t0]])
        return out_ids, out_mask

    def _windowed_single_turn() -> Optional[tuple[list[int], list[bool]]]:
        """Truncate the single supervised turn t0 as full header + trailing
        content window, with the immediate predecessor (whole or truncated)
        reserved ahead of it. Returns None when even that cannot fit (caller
        must then skip the record rather than emit a userless [assistant])."""
        if header_len >= chunk_len:
            return None
        if t0 == 0:
            pred_ids: list[int] = []
            pred_mask: list[bool] = []
        else:
            # P1-1 round 5: split the budget so the assistant turn keeps a
            # meaningful share (at least half the chunk, or its full turn when
            # shorter) instead of handing everything to the predecessor and
            # leaving a 1-token empty assistant target.
            asst_turn_len = bounds[t0 + 1] - seg_start
            want_asst = min(asst_turn_len, max(header_len + 1, chunk_len // 2))
            pred_budget = chunk_len - want_asst
            if pred_budget <= 0:
                return None
            pred = _predecessor_tokens(pred_budget)
            if pred is None:
                return None
            pred_ids, pred_mask = pred
        keep_tail = chunk_len - header_len - len(pred_ids)
        if keep_tail < 1:
            return None
        turn_end = bounds[t0 + 1]
        end = min(turn_end, max(last_sup + 1, seg_start + header_len + keep_tail))
        start = max(seg_start + header_len, end - keep_tail)
        out_ids = pred_ids + list(ids[seg_start:first_sup]) + list(ids[start:end])
        out_mask = pred_mask + list(mask[seg_start:first_sup]) + list(mask[start:end])
        return out_ids, out_mask

    # Candidate core: the whole supervised suffix when it fits, otherwise the
    # maximal run of whole turns from t0. The core is then shrunk from the end
    # (dropping whole turns) until the immediate predecessor can be represented
    # ahead of it — a userless [assistant] core is never emitted (P1-5).
    core_end: Optional[int] = None
    if suffix_len <= chunk_len:
        core_end = len(ids)
    else:
        acc = 0
        k = t0
        while k < len(bounds) - 1 and acc + _turn_len(k) <= chunk_len:
            acc += _turn_len(k)
            k += 1
        if k > t0:
            core_end = bounds[k]

    if core_end is not None:
        while True:
            core_len = core_end - seg_start
            ctx = _context_tokens(chunk_len - core_len)
            if ctx is not None:
                new_ids = ctx[0] + list(ids[seg_start:core_end])
                new_mask = ctx[1] + list(mask[seg_start:core_end])
                break
            # No room for the immediate predecessor: drop the core's last whole
            # turn and retry; skip the record when the core cannot shrink further
            # without losing every supervised token.
            shrink_to: Optional[int] = None
            for i in range(len(bounds) - 1):
                if bounds[i] <= core_end - 1 < bounds[i + 1]:
                    if bounds[i] > seg_start:
                        shrink_to = bounds[i]
                    break
            if shrink_to is not None and any(mask[seg_start:shrink_to]):
                core_end = shrink_to
                continue
            # Single-turn core that cannot shrink by whole turns: window-truncate
            # it with the predecessor reserved; skip when even that is impossible.
            if core_end == bounds[t0 + 1]:
                win = _windowed_single_turn()
                if win is not None:
                    new_ids, new_mask = win
                    break
            return [], []
    else:
        # Not even one whole turn from t0 fits: window-truncate the single
        # supervised turn (predecessor reserved), or skip when impossible.
        if header_len < chunk_len:
            win = _windowed_single_turn()
            if win is None:
                return [], []
            new_ids, new_mask = win
        else:
            # Pathological header (>= chunk_len): last-resort window ending at
            # the last supervised token, with no context prefix.
            end = min(len(ids), max(last_sup + 1, chunk_len))
            start = max(0, end - chunk_len)
            new_ids = list(ids[start:end])
            new_mask = list(mask[start:end])
    if new_mask and new_mask[0]:
        new_mask[0] = False
    return new_ids, new_mask


def pack_sft_sequences(
    examples: Iterable[tuple],
    seq_len: int,
    separator_id: int = QWEN_EOT_TOKEN_ID,
    pad_id: Optional[int] = None,
    im_start_id: int = QWEN_IM_START_TOKEN_ID,
    im_end_id: Optional[int] = None,
    newline_ids: Optional[list[int]] = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Pack variable-length (token_ids, loss_mask) conversations on whole-conversation boundaries.

    Never splits a conversation across two blocks (so no block ever starts mid-assistant-turn
    with orphaned supervised tokens). Conversations longer than `seq_len + 1` are truncated
    on turn boundaries (see `_truncate_sft_conversation`: the assistant header is never
    dropped and no kept segment starts mid-turn). Any trailing space in a
    flushed block is padded with `pad_id` (defaulting to `separator_id`) and `-100` labels.

    WARNING: packing places multiple documents in one block and the model applies
    full causal attention across the whole block (no document masking), so tokens
    of one document attend to previous documents. Use `iter_padded_sft_sequences`
    (the --no-pack default) when that cross-document contamination is not wanted.
    """
    chunk_len = seq_len + 1
    fill_id = int(separator_id if pad_id is None else pad_id)
    buf_ids: list[int] = []
    buf_mask: list[bool] = []

    def _make_block(ids_in: list[int], mask_in: list[bool]) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if len(ids_in) < chunk_len:
            pad_n = chunk_len - len(ids_in)
            blk_ids = ids_in + [fill_id] * pad_n
            blk_mask = mask_in + [False] * pad_n
        else:
            blk_ids = ids_in[:chunk_len]
            blk_mask = mask_in[:chunk_len]
        x = torch.tensor(blk_ids[:-1], dtype=torch.long)
        y = torch.tensor(
            [tok if keep else -100 for tok, keep in zip(blk_ids[1:], blk_mask[1:])],
            dtype=torch.long,
        )
        if bool((y != -100).any().item()):
            return x, y
        return None

    skipped_since_yield = 0
    for ex in examples:
        ids, mask = ex[0], ex[1]
        # Optional third element: role of the conversation's first turn (used to
        # pin a system turn 0 across a context gap, P1-5).
        first_role = ex[2] if len(ex) > 2 else None
        is_raw = bool(ex[3]) if len(ex) > 3 else False
        if not ids:
            continue
        if len(ids) != len(mask):
            raise ValueError(f"Mismatched lengths: ids={len(ids)} vs mask={len(mask)}")

        # Truncate overly long conversations on turn boundaries (P1-9): the
        # assistant header is never dropped and no kept segment starts mid-turn.
        if len(ids) > chunk_len:
            ids, mask = _truncate_sft_conversation(
                ids, mask, chunk_len, im_start_id,
                im_end_id=im_end_id, newline_ids=newline_ids, first_turn_role=first_role,
                flat_sequence=is_raw,
            )

        # Ensure index 0 is never supervised regardless of packing position.
        if mask and mask[0]:
            mask = list(mask)
            mask[0] = False

        # Skip conversations that contribute no supervised assistant target.
        if not ids or not any(mask[1:]):
            skipped_since_yield += 1
            if skipped_since_yield >= 10_000:
                raise ValueError(
                    f"Skipped {skipped_since_yield} consecutive SFT examples with no supervised "
                    f"tokens fitting seq_len={seq_len}."
                )
            continue

        needed = len(ids) + (1 if buf_ids else 0)
        if buf_ids and len(buf_ids) + needed > chunk_len:
            blk = _make_block(buf_ids, buf_mask)
            buf_ids = []
            buf_mask = []
            if blk is not None:
                skipped_since_yield = 0
                yield blk

        if buf_ids:
            buf_ids.append(separator_id)
            buf_mask.append(False)
        buf_ids.extend(ids)
        buf_mask.extend(mask)

        if len(buf_ids) >= chunk_len:
            blk = _make_block(buf_ids, buf_mask)
            buf_ids = []
            buf_mask = []
            if blk is not None:
                skipped_since_yield = 0
                yield blk

    if buf_ids:
        blk = _make_block(buf_ids, buf_mask)
        if blk is not None:
            yield blk


def iter_padded_sft_sequences(
    examples: Iterable[tuple],
    seq_len: int,
    pad_id: int = QWEN_EOT_TOKEN_ID,
    im_start_id: int = QWEN_IM_START_TOKEN_ID,
    real_lens: Optional[list] = None,
    im_end_id: Optional[int] = None,
    newline_ids: Optional[list[int]] = None,
    batch_size: int = 1,
    bucket_window_mult: int = 8,
    pad_multiple: int = 64,
    seed: int = 0,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield ONE right-padded block per conversation (no cross-document packing).

    Addendum (e): this is the default SFT batching mode. Each block contains a
    single document, so causal attention can never flow between different
    conversations (packed blocks have no document masking in model.py). Over-long
    conversations are truncated with the same turn-boundary rules as
    `pack_sft_sequences`; conversations with no supervised target are skipped.

    Dynamic length-bucketed padding: each block is right-padded only to its own
    real length rounded up to a multiple of `pad_multiple` (capped at seq_len)
    instead of the full seq_len. When `batch_size` > 1 and `bucket_window_mult` > 1,
    conversations are also grouped into length-homogeneous micro-batches: a megabatch of
    `batch_size * bucket_window_mult` conversations is sorted by real length, split
    into `batch_size`-sized chunks, and the chunk order is shuffled with a seeded
    RNG, so consecutive pulls of `batch_size` items have similar lengths. The batch
    stacker (PackedSFTStream) then pads each micro-batch up to its own max length,
    so total padding drops from O(seq_len) per row to O(intra-batch variance).
    Right-padding only ever appends pad tokens with -100 labels after the real
    tokens, so causal attention never flows between documents and no real token is
    ever truncated by the rounding. Pass `pad_multiple` <= 1 to restore the legacy
    fixed-seq_len padding, and `bucket_window_mult` <= 1 to disable grouping.

    P1-4: when `real_lens` is given, the post-truncation REAL (non-pad) token
    count of every yielded block is appended to it, so callers can account
    --max-tokens in real tokens instead of counting right-padding. The accounting
    is exact in every padding mode.
    """
    chunk_len = seq_len + 1
    fill_id = int(pad_id)
    skipped_since_yield = 0
    pad_multiple = int(pad_multiple)
    batch_size = max(1, int(batch_size))
    # Megabatch grouping activates only with batch_size > 1 AND bucket_window_mult > 1;
    # otherwise items are yielded straight through (per-sequence rounded padding only).
    window = (
        batch_size * int(bucket_window_mult)
        if batch_size > 1 and int(bucket_window_mult) > 1
        else 0
    )
    rng = random.Random(int(seed))

    def _prepare(ex: tuple) -> Optional[tuple[list[int], list[bool], int]]:
        """Validate/truncate one example; returns (ids, mask, real_len) or None."""
        nonlocal skipped_since_yield
        ids, mask = ex[0], ex[1]
        first_role = ex[2] if len(ex) > 2 else None
        is_raw = bool(ex[3]) if len(ex) > 3 else False
        if not ids:
            return None
        if len(ids) != len(mask):
            raise ValueError(f"Mismatched lengths: ids={len(ids)} vs mask={len(mask)}")
        if len(ids) > chunk_len:
            ids, mask = _truncate_sft_conversation(
                ids, mask, chunk_len, im_start_id,
                im_end_id=im_end_id, newline_ids=newline_ids, first_turn_role=first_role,
                flat_sequence=is_raw,
            )
        # Ensure index 0 is never supervised regardless of position.
        if mask and mask[0]:
            mask = list(mask)
            mask[0] = False
        # Skip conversations that contribute no supervised assistant target.
        if not ids or not any(mask[1:]):
            skipped_since_yield += 1
            if skipped_since_yield >= 10_000:
                raise ValueError(
                    f"Skipped {skipped_since_yield} consecutive SFT examples with no supervised "
                    f"tokens fitting seq_len={seq_len}."
                )
            return None
        skipped_since_yield = 0
        # P1-6: real TRAINING-pair tokens = len(ids) - 1 (x = ids[:-1], y = ids[1:]),
        # capped at seq_len so the measured real/padded ratio can never exceed 1.0.
        real_len = min(seq_len, max(0, len(ids) - 1))
        return list(ids), list(mask), real_len

    def _emit(ids: list[int], mask: list[bool], real_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Dynamic padding: round the real length UP to a clean multiple of
        # pad_multiple (capped at seq_len). The rounding can never cut real tokens:
        # ceil(real/m)*m >= real and the seq_len cap is >= real_len by construction.
        if pad_multiple > 1:
            x_len = min(
                seq_len,
                ((max(1, real_len) + pad_multiple - 1) // pad_multiple) * pad_multiple,
            )
        else:
            x_len = seq_len
        target_len = x_len + 1  # ids length so that x = ids[:-1] has x_len tokens
        if len(ids) < target_len:
            pad_n = target_len - len(ids)
            ids = ids + [fill_id] * pad_n
            mask = mask + [False] * pad_n
        else:
            ids = ids[:target_len]
            mask = mask[:target_len]
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(
            [tok if keep else -100 for tok, keep in zip(ids[1:], mask[1:])],
            dtype=torch.long,
        )
        if real_lens is not None:
            real_lens.append(real_len)
        return x, y

    def _drain(buf: list[tuple[list[int], list[bool], int]]) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Sort a megabatch by length, chunk into micro-batches, shuffle chunk order."""
        ordered = sorted(buf, key=lambda t: t[2])
        chunks = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
        rng.shuffle(chunks)
        for chunk in chunks:
            for ids, mask, real_len in chunk:
                yield _emit(ids, mask, real_len)

    if window <= 1:
        # No megabatch grouping (per-sequence rounded padding still applies).
        for ex in examples:
            prep = _prepare(ex)
            if prep is None:
                continue
            yield _emit(*prep)
        return

    buf: list[tuple[list[int], list[bool], int]] = []
    for ex in examples:
        prep = _prepare(ex)
        if prep is None:
            continue
        buf.append(prep)
        if len(buf) >= window:
            yield from _drain(buf)
            buf = []
    if buf:
        yield from _drain(buf)


def encode_sft_record(
    record: dict[str, Any],
    tokenizer,
    *,
    im_start_id: Optional[int] = None,
    im_end_id: Optional[int] = None,
    newline_ids: Optional[list[int]] = None,
    role_header_cache: Optional[dict[str, list[int]]] = None,
    assistant_only: bool = True,
    append_replay_eos: bool = False,
) -> tuple[list[int], list[bool]]:
    """Encode a ChatML conversation, raw MC completion replay, or raw pretraining replay record.

    P1-8: when `append_replay_eos=True`, raw/MC replay records get one supervised
    stop token appended (`<|endoftext|>` for raw_text, `<|im_end|>` for MC replay)
    so replay rows teach termination rather than continuation-only.
    """
    if not isinstance(record, dict):
        return [], []

    # Raw MC-format completion replay (no ChatML wrappers, supervises completion tokens only).
    if "raw_prompt" in record and "raw_completion" in record:
        prompt_ids = tokenizer.encode(_safe_str(record["raw_prompt"]), add_special_tokens=False)
        comp_ids = tokenizer.encode(_safe_str(record["raw_completion"]), add_special_tokens=False)
        if not comp_ids:
            return [], []
        if append_replay_eos:
            stop_id = _resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID)
            eos_id = _resolve_special_id(tokenizer, "<|endoftext|>", QWEN_EOT_TOKEN_ID)
            stop_ids = {int(stop_id), int(eos_id)}
            if int(comp_ids[-1]) not in stop_ids:
                comp_ids = comp_ids + [int(stop_id)]
        ids = prompt_ids + comp_ids
        mask = [False] * len(prompt_ids) + [True] * len(comp_ids)
        if not prompt_ids and mask:
            mask[0] = False
        return ids, mask

    # Raw pretraining text replay (no ChatML wrappers, supervises all tokens after index 0).
    if "raw_text" in record or ("text" in record and "messages" not in record and "conversations" not in record):
        raw_val = record["raw_text"] if "raw_text" in record else record["text"]
        ids = tokenizer.encode(_safe_str(raw_val), add_special_tokens=False)
        if len(ids) < 2:
            return [], []
        mask = [False] + [True] * (len(ids) - 1)
        if append_replay_eos:
            eos_id = _resolve_special_id(tokenizer, "<|endoftext|>", QWEN_EOT_TOKEN_ID)
            if int(ids[-1]) != int(eos_id):
                ids = ids + [int(eos_id)]
                mask = mask + [True]
        return ids, mask

    msgs = normalize_messages(record)
    if not msgs:
        return [], []
    return format_chatml_with_mask(
        msgs,
        tokenizer,
        im_start_id=im_start_id,
        im_end_id=im_end_id,
        newline_ids=newline_ids,
        role_header_cache=role_header_cache,
        assistant_only=assistant_only,
        supervise_last_assistant_only=bool(record.get("supervise_last_assistant_only", False)),
    )


def _sft_record_real_len(
    record: dict[str, Any],
    tokenizer,
    *,
    seq_len: int,
    im_start_id: int,
    im_end_id: int,
    newline_ids: list[int],
    role_header_cache: dict[str, list[int]],
    assistant_only: bool,
    append_replay_eos: bool,
) -> Optional[int]:
    """Post-truncation real (non-pad) token count for one SFT record.

    Mirrors `iter_padded_sft_sequences._prepare` exactly: skip empty records /
    records without any supervised assistant target; truncate over-long
    conversations on turn boundaries; real training-pair tokens = len(ids) - 1
    capped at seq_len. Returns None when the record is skipped.
    """
    ids, mask = encode_sft_record(
        record,
        tokenizer,
        im_start_id=im_start_id,
        im_end_id=im_end_id,
        newline_ids=newline_ids,
        role_header_cache=role_header_cache,
        assistant_only=assistant_only,
        append_replay_eos=append_replay_eos,
    )
    if not ids:
        return None
    first_role = None
    is_raw = False
    if isinstance(record, dict):
        is_raw = (
            ("raw_prompt" in record and "raw_completion" in record)
            or "raw_text" in record
            or (
                "text" in record
                and "messages" not in record
                and "conversations" not in record
            )
        )
        if not is_raw:
            msgs = normalize_messages(record)
            if msgs:
                first_role = str(msgs[0].get("role", "")).strip().lower()
    chunk_len = int(seq_len) + 1
    if len(ids) > chunk_len:
        ids, mask = _truncate_sft_conversation(
            ids,
            mask,
            chunk_len,
            im_start_id,
            im_end_id=im_end_id,
            newline_ids=newline_ids,
            first_turn_role=first_role,
            flat_sequence=is_raw,
        )
    if mask and mask[0]:
        mask = list(mask)
        mask[0] = False
    if not ids or not any(mask[1:]):
        return None
    return min(int(seq_len), max(0, len(ids) - 1))


def iter_sft_records(
    jsonl_path: str = "",
    hf_dataset: str = "HuggingFaceTB/smoltalk",
    hf_config: str = "all",
    hf_split: str = "train",
    seed: int = 42,
    shuffle_buffer: int = 10_000,
) -> Iterator[dict[str, Any]]:
    """Yield raw SFT dict records indefinitely (epochs repeat with reshuffling)."""
    if jsonl_path:
        p = Path(jsonl_path)
        records: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as err:
                    raise ValueError(f"{p}:{lineno}: invalid JSON: {err}") from err
        if not records:
            raise ValueError(f"No records found in {p}")
        # Yield one epoch then stop so PackedSFTStream observes StopIteration,
        # increments `epoch`, and reshuffles with seed + epoch (P1-32).
        rng = random.Random(seed)
        idxs = list(range(len(records)))
        rng.shuffle(idxs)
        for i in idxs:
            yield records[i]
        return
    else:
        from datasets import load_dataset

        epoch = 0
        while True:
            ds = load_dataset(
                hf_dataset,
                name=(hf_config if hf_config else None),
                split=hf_split,
                streaming=True,
            )
            ds = ds.shuffle(seed=seed + epoch, buffer_size=shuffle_buffer)
            for row in ds:
                yield dict(row)
            epoch += 1


def _pad_seq_to(t: torch.Tensor, target_len: int, value: int) -> torch.Tensor:
    """Right-pad a 1-D token/label tensor to target_len with a constant value."""
    n = int(target_len) - int(t.shape[0])
    if n <= 0:
        return t
    pad = torch.full((n,), int(value), dtype=t.dtype)
    return torch.cat([t, pad], dim=0)


class PackedSFTStream:
    """Resumable batching iterator over whole-conversation-packed Qwen ChatML SFT sequences.

    Supports optional background thread prefetching (`prefetch_batches > 0`) so CPU
    tokenization and HF streaming overlap with GPU compute, while preserving exact
    `state_dict()` / `load_state_dict()` resume snapshots via `next_batch_with_state()`.
    """

    def __init__(
        self,
        tokenizer,
        seq_len: int,
        batch_size: int,
        jsonl_path: str = "",
        hf_dataset: str = "HuggingFaceTB/smoltalk",
        hf_config: str = "all",
        hf_split: str = "train",
        seed: int = 42,
        pin_memory: bool = False,
        prefetch_batches: int = 0,
        assistant_only: bool = True,
        pack: bool = False,
        pad_multiple: int = 64,
        bucket_window_mult: int = 8,
        grad_accum: int = 1,
        append_replay_eos: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.grad_accum = max(1, int(grad_accum))
        self.append_replay_eos = bool(append_replay_eos)
        self.jsonl_path = jsonl_path
        self.hf_dataset = hf_dataset
        self.hf_config = hf_config
        self.hf_split = hf_split
        self.seed = int(seed)
        self.pin_memory = bool(pin_memory)
        self.prefetch_batches = max(0, int(prefetch_batches))
        self.assistant_only = bool(assistant_only)
        # P2-12: default aligns with the CLI (--no-pack). pack=True packs multiple
        # documents per block (cross-document attention contamination: model.py has
        # no document masking); pack=False yields one padded block per conversation.
        self.pack = bool(pack)
        # Dynamic length-bucketed padding (no-pack mode only): each sequence is
        # padded to its own length rounded up to a multiple of pad_multiple, and
        # sequences are grouped into length-homogeneous micro-batches.
        self.pad_multiple = int(pad_multiple)
        self.bucket_window_mult = int(bucket_window_mult)
        # P1-4: exact REAL (non-pad) tokens pulled so far (no-pack mode only).
        self.real_tokens_yielded = 0
        self._real_lens: list = []
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = QWEN_EOT_TOKEN_ID
        self.pad_id = int(pad_id)

        self._im_start_id = _resolve_special_id(tokenizer, "<|im_start|>", QWEN_IM_START_TOKEN_ID)
        self._im_end_id = _resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID)
        self._newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        self._role_header_cache: dict[str, list[int]] = {}

        self.batches_yielded = 0
        self.epoch = 0
        self._last_consumed_state: dict[str, Any] = {
            "batches_yielded": 0,
            "seed": self.seed,
            "epoch": 0,
            "pack": self.pack,
            "real_tokens_yielded": 0,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "grad_accum": self.grad_accum,
        }
        self._lock = threading.Lock()
        self._prefetch_q: Optional[queue.Queue] = None
        self._prefetch_stop: Optional[threading.Event] = None
        self._prefetch_thread: Optional[threading.Thread] = None
        self._prefetch_error: Optional[BaseException] = None
        self._reset_iter()
        if self.prefetch_batches > 0:
            self._start_prefetch()

    def estimate_real_tokens_per_example(
        self,
        max_samples: int = 0,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """Estimate mean real (non-pad) tokens per valid example.

        Uses the exact same encode / turn-truncation / skip rules as the data
        stream (`_sft_record_real_len`). For local JSONL datasets `max_samples=0`
        scans the full dataset deterministically; a positive `max_samples` draws
        a deterministic reservoir sample. HF streams are sampled up to
        `max_samples` (default 8192) because they are unbounded.
        """
        rng = random.Random(self.seed if seed is None else int(seed))
        cache: dict[str, list[int]] = {}
        total = 0
        valid = 0
        scanned = 0

        def _add(rec: dict[str, Any]) -> None:
            nonlocal total, valid, scanned
            scanned += 1
            real = _sft_record_real_len(
                rec,
                self.tokenizer,
                seq_len=self.seq_len,
                im_start_id=self._im_start_id,
                im_end_id=self._im_end_id,
                newline_ids=self._newline_ids,
                role_header_cache=cache,
                assistant_only=self.assistant_only,
                append_replay_eos=self.append_replay_eos,
            )
            if real is not None:
                total += int(real)
                valid += 1

        full_dataset = False
        if self.jsonl_path:
            p = Path(self.jsonl_path)
            if not p.is_file():
                raise FileNotFoundError(f"SFT JSONL not found: {self.jsonl_path}")
            if max_samples <= 0:
                full_dataset = True
                with p.open("r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        _add(json.loads(line))
            else:
                reservoir: list[str] = []
                seen = 0
                with p.open("r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        seen += 1
                        if len(reservoir) < max_samples:
                            reservoir.append(line)
                        else:
                            j = rng.randint(0, seen - 1)
                            if j < max_samples:
                                reservoir[j] = line
                for line in reservoir:
                    _add(json.loads(line))
        else:
            sample_limit = int(max_samples) if max_samples > 0 else 8192
            for rec in iter_sft_records(
                jsonl_path="",
                hf_dataset=self.hf_dataset,
                hf_config=self.hf_config,
                hf_split=self.hf_split,
                seed=self.seed + self.epoch,
            ):
                _add(rec)
                if scanned >= sample_limit:
                    break
        mean = float(total) / float(valid) if valid else 0.0
        return {
            "mean_real_tokens_per_example": mean,
            "n_records_scanned": scanned,
            "n_valid": valid,
            "full_dataset": full_dataset,
        }

    def _reset_iter(self) -> None:
        def _encoded_iter() -> Iterator[tuple]:
            for rec in iter_sft_records(
                jsonl_path=self.jsonl_path,
                hf_dataset=self.hf_dataset,
                hf_config=self.hf_config,
                hf_split=self.hf_split,
                seed=self.seed + self.epoch,
            ):
                ids, mask = encode_sft_record(
                    rec,
                    self.tokenizer,
                    im_start_id=self._im_start_id,
                    im_end_id=self._im_end_id,
                    newline_ids=self._newline_ids,
                    role_header_cache=self._role_header_cache,
                    assistant_only=self.assistant_only,
                    append_replay_eos=self.append_replay_eos,
                )
                if not ids:
                    continue
                # P1-5: thread the first turn's role so truncation can pin a
                # system turn 0 across a context gap (and never a non-system one).
                first_role = None
                is_raw = False
                if isinstance(rec, dict):
                    is_raw = (
                        ("raw_prompt" in rec and "raw_completion" in rec)
                        or "raw_text" in rec
                        or ("text" in rec and "messages" not in rec and "conversations" not in rec)
                    )
                    if not is_raw:
                        msgs = normalize_messages(rec)
                        if msgs:
                            first_role = str(msgs[0].get("role", "")).strip().lower()
                yield ids, mask, first_role, is_raw

        if self.pack:
            self._pack_iter = pack_sft_sequences(
                _encoded_iter(),
                seq_len=self.seq_len,
                separator_id=self.pad_id,
                pad_id=self.pad_id,
                im_start_id=self._im_start_id,
                im_end_id=self._im_end_id,
                newline_ids=self._newline_ids,
            )
        else:
            self._real_lens = []
            self._pack_iter = iter_padded_sft_sequences(
                _encoded_iter(),
                seq_len=self.seq_len,
                pad_id=self.pad_id,
                im_start_id=self._im_start_id,
                real_lens=self._real_lens,
                im_end_id=self._im_end_id,
                newline_ids=self._newline_ids,
                batch_size=self.batch_size,
                bucket_window_mult=self.bucket_window_mult,
                pad_multiple=self.pad_multiple,
                seed=self.seed + self.epoch,
            )

    def _next_packed_item_unlocked(self) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            item = next(self._pack_iter)
        except StopIteration:
            self.epoch += 1
            self._reset_iter()
            try:
                item = next(self._pack_iter)
            except StopIteration as err:
                raise ValueError("SFT stream yielded zero packed sequences") from err
        if not self.pack:
            # P1-4: consume the real (non-pad) length the generator recorded for
            # this exact item (producer/consumer are balanced under the lock).
            real = self._real_lens.pop(0) if self._real_lens else self.seq_len
            self.real_tokens_yielded += int(real)
        return item

    def _produce_batch_unlocked(self) -> tuple[tuple[torch.Tensor, torch.Tensor], dict[str, Any]]:
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        with self._lock:
            for _ in range(self.batch_size):
                x, y = self._next_packed_item_unlocked()
                xs.append(x)
                ys.append(y)
            self.batches_yielded += 1
            snap = {
                "batches_yielded": self.batches_yielded,
                "seed": self.seed,
                "epoch": self.epoch,
                "pack": self.pack,
                "real_tokens_yielded": self.real_tokens_yielded,
                "batch_size": self.batch_size,
                "seq_len": self.seq_len,
                "grad_accum": self.grad_accum,
            }
        # Dynamic length-bucketed padding: no-pack items arrive padded to their own
        # rounded length, so pad every item up to THIS micro-batch's max length
        # before stacking (pack mode and legacy fixed padding are already uniform,
        # which makes this a no-op there). Right-padding appends pad_id tokens with
        # -100 labels after the real tokens, so real positions never attend to pads
        # and cross-document attention leakage stays zero.
        max_len = max(int(x.shape[0]) for x in xs)
        if any(int(x.shape[0]) < max_len for x in xs):
            xs = [_pad_seq_to(x, max_len, self.pad_id) for x in xs]
            ys = [_pad_seq_to(y, max_len, -100) for y in ys]
        bx = torch.stack(xs, dim=0)
        by = torch.stack(ys, dim=0)
        if self.pin_memory and torch.cuda.is_available():
            bx = bx.pin_memory()
            by = by.pin_memory()
        return (bx, by), snap

    def _start_prefetch(self) -> None:
        if self.prefetch_batches <= 0:
            return
        if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
            return
        self._prefetch_error = None
        q: queue.Queue = queue.Queue(maxsize=self.prefetch_batches)
        stop_ev = threading.Event()
        self._prefetch_q = q
        self._prefetch_stop = stop_ev

        def _worker() -> None:
            while not stop_ev.is_set():
                try:
                    item = self._produce_batch_unlocked()
                except BaseException as exc:
                    self._prefetch_error = exc
                    while not stop_ev.is_set():
                        try:
                            q.put(exc, timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    return
                while not stop_ev.is_set():
                    try:
                        q.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        continue

        t = threading.Thread(target=_worker, daemon=True)
        self._prefetch_thread = t
        t.start()

    def _stop_prefetch(self) -> None:
        stop_ev = self._prefetch_stop
        q = self._prefetch_q
        t = self._prefetch_thread
        if stop_ev is not None:
            stop_ev.set()
        if q is not None:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        if t is not None:
            # P1-32: join without abandoning a still-running worker; starting a
            # second worker after a 5s timeout raced on the shared stream iterator.
            t.join()
        self._prefetch_thread = None
        self._prefetch_stop = None
        self._prefetch_q = None

    def next_batch_with_state(self) -> tuple[tuple[torch.Tensor, torch.Tensor], dict[str, Any]]:
        if self._prefetch_error is not None:
            raise self._prefetch_error
        q = self._prefetch_q
        t = self._prefetch_thread
        if q is not None:
            while True:
                try:
                    item = q.get(timeout=0.5)
                    break
                except queue.Empty:
                    if self._prefetch_error is not None:
                        raise self._prefetch_error
                    if t is not None and not t.is_alive():
                        raise RuntimeError("PackedSFTStream prefetch worker exited unexpectedly")
            if isinstance(item, BaseException):
                self._prefetch_error = item
                raise item
            batch, snap = item
            self._last_consumed_state = snap
            return batch, dict(snap)
        batch, snap = self._produce_batch_unlocked()
        self._last_consumed_state = snap
        return batch, dict(snap)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _ = self.next_batch_with_state()
        return batch

    def state_dict(self) -> dict[str, Any]:
        return dict(self._last_consumed_state)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        was_prefetching = self._prefetch_thread is not None
        self._stop_prefetch()
        # P2-12: resuming with a different packing mode than the snapshot is
        # invalid (the batch layout differs); fail loudly instead of silently
        # resuming on a different data order.
        if "pack" in state and bool(state["pack"]) != self.pack:
            raise ValueError(
                f"resume data_state pack={state['pack']} does not match stream pack={self.pack}; "
                f"resume with the same --pack/--no-pack mode as the checkpoint"
            )
        # P1-9: validate batch_size/seq_len/grad_accum persisted in data_state. A
        # mismatch silently mis-cursors the fast-forward or shifts the token budget;
        # legacy snapshots missing these keys warn loudly instead of silently
        # restarting/altering the data cursor.
        for key, expected in (
            ("batch_size", self.batch_size),
            ("seq_len", self.seq_len),
            ("grad_accum", self.grad_accum),
        ):
            if key not in state:
                warnings.warn(
                    f"[sft-warn] resume data_state is missing {key!r} (legacy checkpoint); "
                    f"assuming current {key}={expected}. Verify the resume args match the "
                    "original run: a changed batch_size/seq_len/grad_accum cannot be "
                    "detected and may mis-cursor the data stream.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            if int(state[key]) != int(expected):
                raise ValueError(
                    f"resume data_state {key}={state[key]} does not match current "
                    f"{key}={expected}; resume with the same --batch-size/--seq-len/"
                    "--grad-accum as the checkpoint"
                )
        target_batches = int(state.get("batches_yielded", 0))
        with self._lock:
            if "seed" in state:
                self.seed = int(state["seed"])
            self.epoch = 0
            self.batches_yielded = 0
            # P2-8: reset the real-token counter BEFORE fast-forwarding so legacy
            # states (no real_tokens_yielded key) and reused streams never carry
            # stale counts into the re-counted skip-ahead.
            self.real_tokens_yielded = 0
            self._reset_iter()
            # Advance packed iterator directly without allocating stacked/pinned batch tensors.
            for _ in range(target_batches):
                for _ in range(self.batch_size):
                    self._next_packed_item_unlocked()
                self.batches_yielded += 1
            # P1-4: restore the exact real-token counter from the snapshot (the
            # fast-forward above re-counted the skipped batches; the snapshot
            # value is authoritative for consumed tokens).
            if "real_tokens_yielded" in state:
                self.real_tokens_yielded = int(state["real_tokens_yielded"])
            self._last_consumed_state = {
                "batches_yielded": self.batches_yielded,
                "seed": self.seed,
                "epoch": self.epoch,
                "pack": self.pack,
                "real_tokens_yielded": self.real_tokens_yielded,
                "batch_size": self.batch_size,
                "seq_len": self.seq_len,
                "grad_accum": self.grad_accum,
            }
        if was_prefetching:
            self._start_prefetch()

    def close(self) -> None:
        self._stop_prefetch()

    def __enter__(self) -> "PackedSFTStream":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _sample_aux_exit_index(
    cfg,
    deep_supervision: str,
    step_num_loops: int,
    global_micro: int,
    aux_exit_every: int = 4,
) -> int:
    """Stochastic aux_exit index for one micro-step, mirroring train.py (P1-3b).

    Exits below `cfg.r_min_sup` are NEVER supervised: choices are drawn from
    [r_min_sup, step_num_loops - 2] (n_aux_choices = step_num_loops - 1 - r_min_sup),
    and -1 (final-exit only) is returned when deep supervision is off, when no
    aux choice exists (n_aux_choices <= 0), or on non-sampling micro-steps.
    `aux_exit_every` controls the sampling cadence (legacy default 4; SFT CLI
    defaults to 1 so every micro-batch carries intermediate-exit supervision).
    """
    if step_num_loops <= 1:
        return -1
    r_min_sup = max(0, int(getattr(cfg, "r_min_sup", 0)))
    n_aux_choices = step_num_loops - 1 - r_min_sup
    every = max(1, int(aux_exit_every))
    if deep_supervision == "stochastic" and n_aux_choices > 0:
        if global_micro % every == 0:
            return r_min_sup + ((global_micro // every) % n_aux_choices)
        return -1
    return -1



# ---------------------------------------------------------------------------
# Training upgrades: doc boundary ids, L2-SP, KL anchor, preferences, EMA
# ---------------------------------------------------------------------------


def _same_ckpt_path(a: str, b: str) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except Exception:
        return str(a) == str(b)


def _parse_doc_boundary_token_ids(spec: Any) -> tuple[int, ...]:
    """Parse a comma/space-separated list of explicit doc-boundary token IDs."""
    if spec is None:
        return ()
    if isinstance(spec, (tuple, list, set)):
        return tuple(int(x) for x in spec)
    text = str(spec).strip()
    if not text:
        return ()
    parts = [p for p in text.replace(" ", ",").split(",") if p.strip()]
    try:
        return tuple(int(p) for p in parts)
    except ValueError as err:
        raise ValueError(
            f"--doc-boundary-token-ids must be comma-separated integers, got {spec!r}"
        ) from err


def _resolve_sft_compile_config(args: argparse.Namespace) -> tuple[str, Optional[bool]]:
    """Resolve (effective compile_mode, dynamic) for SFT (C4).

    `--no-pack` dynamic-T training cannot safely use inductor CUDA graphs (each
    variable T/R/aux shape captures a new graph). Downgrade graph-backed compile
    modes to a no-cudagraph mode so CUDAGraphs stay off for dynamic shapes.
    """
    pack = bool(getattr(args, "pack", False))
    compile_mode = str(getattr(args, "compile_mode", "default"))
    dynamic: Optional[bool] = None
    if not pack:
        if compile_mode in ("reduce-overhead", "max-autotune"):
            warnings.warn(
                f"train_sft: --no-pack with --compile-mode {compile_mode} uses CUDA graphs "
                "and conflicts with dynamic sequence lengths; disabling inductor CUDA graphs "
                "for this run (effective mode "
                f"{'max-autotune-no-cudagraphs' if compile_mode == 'max-autotune' else 'default'}).",
                UserWarning,
                stacklevel=2,
            )
            compile_mode = (
                "max-autotune-no-cudagraphs"
                if compile_mode == "max-autotune"
                else "default"
            )
        dynamic = True
    return compile_mode, dynamic


def _resolve_lr_steps(
    total_steps: int, warmup_frac: float, decay_frac: float
) -> tuple[int, int]:
    """Resolve warmup/decay step counts, clamping tiny runs to >=1 when requested."""
    total = max(1, int(total_steps))
    wf = float(warmup_frac)
    df = float(decay_frac)
    if not (0.0 <= wf <= 1.0):
        raise ValueError(f"warmup_frac must be in [0, 1], got {warmup_frac}")
    if not (0.0 <= df <= 1.0):
        raise ValueError(f"decay_frac must be in [0, 1], got {decay_frac}")
    if wf + df > 1.0 + 1e-9:
        raise ValueError(
            f"warmup_frac + decay_frac must be <= 1.0, got {wf} + {df} = {wf + df}"
        )
    warmup_steps = 0
    if wf > 0.0 and total > 1:
        warmup_steps = max(1, int(round(total * wf)))
    decay_steps = 0
    if df > 0.0 and total > 1:
        decay_steps = max(1, int(round(total * df)))
    warmup_steps = min(warmup_steps, max(0, total - 1))
    decay_steps = min(decay_steps, max(0, total - 1))
    return warmup_steps, decay_steps


def _effective_lr_step(
    step_index: int,
    total_steps: int,
    tokens_after_step: int,
    max_tokens: int,
    max_steps: int = 0,
) -> int:
    """Return the LR schedule step index using max(step_progress, token_progress).

    `step_index` is 0-based (step - 1). When a positive token budget is active,
    token progress is projected AFTER the current step so a --max-tokens
    termination always reaches token_progress=1.0 and anneals WSD fully to
    min_lr, even if real tokens/step fluctuates or the persisted total_steps is
    stale. When `--max-steps > 0` is the explicit step budget, token progress is
    ignored so a preset --max-tokens value cannot decay WSD prematurely. Floored
    to an integer index so warmup can never exceed 1.0x base lr.
    """
    denom = max(1, int(total_steps) - 1)
    step_progress = min(1.0, max(0.0, float(step_index) / denom))
    if int(max_steps or 0) > 0:
        progress = step_progress
    elif int(max_tokens or 0) > 0:
        token_progress = min(
            1.0,
            max(0.0, float(tokens_after_step) / float(int(max_tokens))),
        )
        progress = max(step_progress, token_progress)
    else:
        progress = step_progress
    return max(0, min(denom, int(progress * denom)))


def _strip_optional_unused_aux_keys(
    model: torch.nn.Module,
    cfg: ModelConfig,
    state_dict: dict[str, Any],
) -> dict[str, Any]:
    """Drop optional Stage-1/2 aux keys (e.g. loop_mtp_proj.weight) when unused in SFT.

    Keeps Stage 1/2 -> SFT checkpoint loading resilient even before model.py's
    _load_from_state_dict pops loop_mtp_proj.weight (P0-01).
    """
    raw = unwrap_model(model)
    if (
        "loop_mtp_proj.weight" in state_dict
        and getattr(raw, "loop_mtp_proj", None) is None
        and float(getattr(cfg, "loop_mtp_weight", 0.0) or 0.0) == 0.0
    ):
        state_dict = dict(state_dict)
        state_dict.pop("loop_mtp_proj.weight", None)
        warnings.warn(
            "[sft] dropped unused 'loop_mtp_proj.weight' from loaded state_dict "
            "(model.loop_mtp_proj is None and cfg.loop_mtp_weight == 0.0).",
            RuntimeWarning,
            stacklevel=2,
        )
    return state_dict


def _configure_grad_checkpointing(
    model: torch.nn.Module,
    cfg: ModelConfig,
    ckpt_mode: str,
    *,
    ckpt_trigger_r: int = 4,
    ckpt_from_loop: int = 3,
) -> tuple[str, int, int]:
    """Forward grad-checkpointing config safely to model.set_grad_checkpointing (P0-05).

    Enforces Wave 4 B-6 LC-MoA guard (from_loop <= 3, fallback 2) and inspects
    model.set_grad_checkpointing signature / VALID_CKPT_MODES so tail_loop works
    cleanly on HEAD 69565ad (falling back to 'loop') AND activates trigger_r /
    from_loop once Wave 4 lands in model.py.
    """
    eff_mode = str(ckpt_mode).lower()
    eff_trigger_r = max(1, int(ckpt_trigger_r))
    eff_from_loop = max(0, int(ckpt_from_loop))

    # Wave 4 B-6 LC-MoA guard: never run use_lc_moa with tail_loop from_loop > 3.
    if eff_mode == "tail_loop" and bool(getattr(cfg, "use_lc_moa", False)):
        if eff_from_loop > 3:
            warnings.warn(
                f"[sft] B-6 LC-MoA guard: --ckpt-from-loop={eff_from_loop} > 3 risks "
                "98-113 GiB OOM with use_lc_moa=True; falling back to ckpt_from_loop=2.",
                RuntimeWarning,
                stacklevel=2,
            )
            eff_from_loop = 2

    raw = unwrap_model(model)
    set_ckpt_fn = raw.set_grad_checkpointing
    valid_modes = getattr(raw, "VALID_CKPT_MODES", None)
    if (
        eff_mode == "tail_loop"
        and valid_modes is not None
        and "tail_loop" not in valid_modes
    ):
        warnings.warn(
            "[sft] model.set_grad_checkpointing does not yet support 'tail_loop' "
            f"(VALID_CKPT_MODES={valid_modes}); falling back to 'loop'.",
            RuntimeWarning,
            stacklevel=2,
        )
        eff_mode = "loop"

    sig_params = inspect.signature(set_ckpt_fn).parameters
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    )
    call_kw: dict[str, Any] = {}
    if has_var_kw or "trigger_r" in sig_params:
        call_kw["trigger_r"] = eff_trigger_r
    if has_var_kw or "from_loop" in sig_params:
        call_kw["from_loop"] = eff_from_loop
    set_ckpt_fn(eff_mode, **call_kw)
    return eff_mode, eff_trigger_r, eff_from_loop


def _resolve_effective_engram_uni_lr_mult(
    engram_lr_mult: float,
    engram_uni_lr_mult: Optional[float],
) -> float:
    """Unified P0-14 resolution for engram_uni LR multiplier.

    When --engram-uni-lr-mult is None:
      - engram_lr_mult == 0.0 -> 0.0 (freezes both engram_hash and engram_uni)
      - 0.0 < engram_lr_mult < 1.0 -> engram_lr_mult (damped SFT never leaks 1.0x)
      - engram_lr_mult >= 1.0 -> 1.0
    """
    if engram_uni_lr_mult is not None:
        return float(engram_uni_lr_mult)
    em = float(engram_lr_mult)
    if em == 0.0:
        return 0.0
    if 0.0 < em < 1.0:
        return min(1.0, em)
    return 1.0


def _apply_engram_uni_lr_mult_compat(
    optimizer: torch.optim.Optimizer,
    model: torch.nn.Module,
    cfg: ModelConfig,
    *,
    base_lr: float,
    weight_decay: float,
    engram_weight_decay: float,
    engram_lr_mult: float,
    eff_engram_uni_lr_mult: float,
) -> None:
    """Fallback split of engram_uni.weight into its own param group before optim.py P0-14 lands.

    Prevents damped SFT (--engram-lr-mult 0.05) from leaking 1.0x backbone LR into
    engram_table.engram_uni.weight when engram_split_uni_optim=True.
    """
    raw = unwrap_model(model)
    eng = getattr(raw, "engram_table", None)
    uni_mod = getattr(eng, "engram_uni", None) if eng is not None else None
    uni_p = getattr(uni_mod, "weight", None) if uni_mod is not None else None
    if uni_p is None or not uni_p.requires_grad:
        return
    target_lr = float(base_lr) * float(eff_engram_uni_lr_mult)
    split_uni = bool(getattr(cfg, "engram_split_uni_optim", False))
    target_wd = float(weight_decay) if split_uni else float(engram_weight_decay)
    for g in optimizer.param_groups:
        params = g.get("params", [])
        if any(p is uni_p for p in params):
            cur_lr = float(g.get("base_lr", g.get("lr", 0.0)))
            if abs(cur_lr - target_lr) <= 1e-12 * max(1.0, abs(target_lr)):
                return
            g["params"] = [p for p in params if p is not uni_p]
            new_group: dict[str, Any] = {
                "name": "engram_uni",
                "params": [uni_p],
                "lr": target_lr,
                "base_lr": target_lr,
                "weight_decay": target_wd,
                "use_muon": False,
                "row_sparse": False,
                "lazy_lion": False,
            }
            for k in ("betas", "eps"):
                if k in g:
                    new_group[k] = g[k]
            optimizer.add_param_group(new_group)
            return


def _snapshot_engram_ema_buffers(
    model: torch.nn.Module,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Clone the 3 FP32 Engram EMA buffers (516 B) without toggling _ema_update_active (B-3)."""
    eng = getattr(unwrap_model(model), "engram_table", None)
    if eng is None or not bool(getattr(eng, "ema_zero_mean", False)):
        return None
    if not (
        hasattr(eng, "ema_mean_uni")
        and hasattr(eng, "ema_mean_hash")
        and hasattr(eng, "ema_steps")
    ):
        return None
    return (
        eng.ema_mean_uni.detach().clone(),
        eng.ema_mean_hash.detach().clone(),
        eng.ema_steps.detach().clone(),
    )


@torch.no_grad()
def _restore_engram_ema_buffers(
    model: torch.nn.Module,
    snap: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    only_if: Optional[torch.Tensor] = None,
) -> None:
    """Restore cloned Engram EMA buffers unconditionally or device-side when only_if is True."""
    if snap is None:
        return
    eng = getattr(unwrap_model(model), "engram_table", None)
    if eng is None or not bool(getattr(eng, "ema_zero_mean", False)):
        return
    u_s, h_s, st_s = snap
    if only_if is not None:
        cond = only_if.detach().to(device=eng.ema_mean_uni.device, dtype=torch.bool).reshape(())
        eng.ema_mean_uni.copy_(torch.where(cond, u_s, eng.ema_mean_uni))
        eng.ema_mean_hash.copy_(torch.where(cond, h_s, eng.ema_mean_hash))
        eng.ema_steps.copy_(torch.where(cond, st_s, eng.ema_steps))
    else:
        eng.ema_mean_uni.copy_(u_s)
        eng.ema_mean_hash.copy_(h_s)
        eng.ema_steps.copy_(st_s)


def _extract_bool_buffer(sd: dict[str, Any], key: str, default: bool = False) -> bool:
    val = sd.get(key)
    if val is None:
        return bool(default)
    if isinstance(val, torch.Tensor):
        return bool(val.detach().cpu().reshape(()).item())
    return bool(val)


def build_l2_sp_anchor_snapshot(
    model: torch.nn.Module, state_dict: dict[str, Any]
) -> dict[str, torch.Tensor]:
    """Snapshot anchor weights for active (requires_grad) params, excluding frozen Engram.

    Matches `model.named_parameters()` after wrapper stripping. Frozen parameters
    (e.g. `engram_table.*` when engram_lr_mult=0) are skipped so they neither cost
    memory nor receive gradients. Fails closed (ValueError) if the anchor and model
    disagree on HadaSmooth folded basis (`_hadasmooth_folded`) or Spelling Bee byte
    tables (`_sb_has_table`, `_sb_byte_ids`, `_sb_byte_mask`) (P0-08).
    """
    clean = _strip_wrapper_prefixes(dict(state_dict))
    raw_model = unwrap_model(model)
    model_sd = raw_model.state_dict()

    # P0-08: fail closed on HadaSmooth folded/unfolded basis mismatch.
    model_folded = _extract_bool_buffer(
        model_sd,
        "_hadasmooth_folded",
        default=bool(getattr(raw_model, "_hadasmooth_folded_py", False)),
    )
    anchor_folded = _extract_bool_buffer(clean, "_hadasmooth_folded", default=False)
    if model_folded != anchor_folded:
        raise ValueError(
            "L2-SP anchor '_hadasmooth_folded' basis mismatch: "
            f"model={model_folded} vs anchor={anchor_folded}; refusing to anchor "
            "across folded/unfolded HadaSmooth weight bases."
        )

    # P0-08: fail closed on Spelling Bee table buffer mismatch (_sb_*).
    model_sb_has = _extract_bool_buffer(
        model_sd,
        "_sb_has_table",
        default=bool(getattr(raw_model, "_sb_has_table_py", False)),
    )
    anchor_sb_has = _extract_bool_buffer(clean, "_sb_has_table", default=False)
    if model_sb_has != anchor_sb_has:
        raise ValueError(
            "L2-SP anchor '_sb_has_table' mismatch: "
            f"model={model_sb_has} vs anchor={anchor_sb_has}; refusing to anchor "
            "across incompatible Spelling Bee tables."
        )
    for sb_key, alias_key in (
        ("_sb_byte_ids", "sb_byte_ids"),
        ("_sb_byte_mask", "sb_byte_mask"),
    ):
        m_val = model_sd.get(sb_key, model_sd.get(alias_key))
        a_val = clean.get(sb_key, clean.get(alias_key))
        if m_val is None and a_val is None:
            continue
        if (m_val is None) != (a_val is None):
            if model_sb_has or anchor_sb_has:
                raise ValueError(
                    f"L2-SP anchor Spelling Bee buffer {sb_key!r} presence mismatch "
                    f"(model_present={m_val is not None}, anchor_present={a_val is not None})."
                )
            continue
        if isinstance(m_val, torch.Tensor) and isinstance(a_val, torch.Tensor):
            if m_val.shape != a_val.shape or not torch.equal(
                m_val.detach().cpu(), a_val.detach().cpu()
            ):
                raise ValueError(
                    f"L2-SP anchor Spelling Bee buffer {sb_key!r} mismatch between "
                    "model and anchor checkpoint."
                )
        elif m_val != a_val:
            raise ValueError(
                f"L2-SP anchor Spelling Bee buffer {sb_key!r} mismatch between "
                "model and anchor checkpoint."
            )

    anchors: dict[str, torch.Tensor] = {}
    for raw_name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        name = raw_name
        while name.startswith("_orig_mod.") or name.startswith("module."):
            name = name.split(".", 1)[1]
        src = clean.get(name)
        if src is None:
            continue
        if src.shape != p.shape:
            raise ValueError(
                f"L2-SP anchor shape mismatch for {name}: anchor {tuple(src.shape)} "
                f"vs model {tuple(p.shape)}"
            )
        anchors[name] = src.detach().to(device=p.device, dtype=torch.float32)
    return anchors


def apply_l2_sp_anchor_grad(
    model: torch.nn.Module,
    anchor_snapshot: dict[str, torch.Tensor],
    l2_sp_lambda: float,
) -> int:
    """Add `2 * lambda * (p - p0)` to `.grad` before gradient clipping.

    Returns the number of parameters that received an anchor gradient term.
    """
    lam = float(l2_sp_lambda)
    if lam <= 0.0 or not anchor_snapshot:
        return 0
    n_applied = 0
    for raw_name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        name = raw_name
        while name.startswith("_orig_mod.") or name.startswith("module."):
            name = name.split(".", 1)[1]
        p0 = anchor_snapshot.get(name)
        if p0 is None:
            continue
        diff = p.detach().to(dtype=torch.float32) - p0.to(
            device=p.device, dtype=torch.float32
        )
        if p.grad.is_sparse:
            grad = p.grad.coalesce()
            p.grad = grad + (2.0 * lam * diff).to(dtype=p.grad.dtype).to_sparse()
        else:
            p.grad.add_(diff.to(device=p.grad.device, dtype=p.grad.dtype), alpha=2.0 * lam)
        n_applied += 1
    return n_applied


def _extend_loop_slots_on_model(
    model: torch.nn.Module,
    cfg_obj: ModelConfig,
    prev_max_trained: int,
    target_max: int,
) -> None:
    """Warm-start newly unlocked loop slots from the last trained slot.

    Mirrors train_grpo._extend_loop_slots_on_model: copies loop_step_emb,
    loop_attn_scales, loop_ffn_scales, v_res_lambdas and optional engram
    loop_gate_bias / loop_gate_temp into slots [prev_max_trained, target_max)
    and clamps cfg.max_trained_loops to cfg.max_loops.
    """
    if not getattr(cfg_obj, "is_looped", False):
        return
    if prev_max_trained >= 1 and int(target_max) > int(prev_max_trained):
        loop_step_emb = getattr(model, "loop_step_emb", None)
        loop_attn_scales = getattr(model, "loop_attn_scales", None)
        loop_ffn_scales = getattr(model, "loop_ffn_scales", None)
        v_res_lambdas = getattr(model, "v_res_lambdas", None)
        engram_core_gate = getattr(model, "engram_core_gate", None)
        loop_gate_bias = (
            getattr(engram_core_gate, "loop_gate_bias", None)
            if engram_core_gate is not None
            else None
        )
        loop_gate_temp = (
            getattr(engram_core_gate, "loop_gate_temp", None)
            if engram_core_gate is not None
            else None
        )
        with torch.no_grad():
            src_idx = int(prev_max_trained) - 1
            slot_end = min(int(target_max), int(cfg_obj.max_loops))
            for slot in range(int(prev_max_trained), slot_end):
                for tensor in (
                    loop_step_emb.weight if loop_step_emb is not None else None,
                    loop_attn_scales,
                    loop_ffn_scales,
                    v_res_lambdas,
                    loop_gate_bias,
                    loop_gate_temp,
                ):
                    if (
                        tensor is not None
                        and src_idx < tensor.shape[0]
                        and slot < tensor.shape[0]
                    ):
                        tensor[slot].copy_(tensor[src_idx])
    trained_loops = max(
        int(getattr(cfg_obj, "max_trained_loops", 0) or 0),
        min(int(target_max), int(cfg_obj.max_loops)),
    )
    cfg_obj.max_trained_loops = trained_loops
    if hasattr(model, "cfg") and getattr(model, "cfg", None) is not None:
        model.cfg.max_trained_loops = trained_loops


def _selective_cast_ref_weights_(ref: torch.nn.Module, ref_dtype: torch.dtype) -> None:
    """Cast 2D Linear and embedding table weights of a frozen ref model to ref_dtype.

    Keeps RMSNorms, RoPE inv_freq, ConformalG2/DeltaLoop/SSMax/sink scalars, biases,
    and EMA buffers in FP32 to avoid precision loss while eliminating per-op FP32->BF16
    autocast weight-cast traffic.
    """
    if ref_dtype not in (torch.bfloat16, torch.float16):
        return
    with torch.no_grad():
        for mod in ref.modules():
            if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
                w = getattr(mod, "weight", None)
                if (
                    isinstance(w, torch.nn.Parameter)
                    and w.is_floating_point()
                    and w.ndim == 2
                ):
                    w.data = w.data.to(dtype=ref_dtype)


def _get_cached_ref_quad_w2(
    raw: torch.nn.Module,
    weight: torch.Tensor,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached `(w2, w_cat=[w, w2])` for a frozen ref model (invalidates on mutation).

    Concatenating `[w, w2]` once lets `_chunked_teacher_topk_logprobs` compute
    `hs @ w^T + (c_det * qs) @ w2^T + b` in a SINGLE `[cs, 2*d_emb] @ [2*d_emb, V]`
    Tensor-Core GEMM with FP32 accumulation and a single logits write (3x less
    logits HBM traffic and zero double-BF16 rounding).
    """
    w_ptr = int(weight.data_ptr())
    w_ver = int(weight._version)
    w_mut = int(getattr(weight, "_w_mut_counter", 0))
    cache = getattr(raw, "_kl_cached_w2", None)
    if (
        cache is not None
        and len(cache) == 6
        and cache[0] == w_ptr
        and cache[1] == w_ver
        and cache[2] == w_mut
        and cache[3] == target_dtype
        and cache[4].device == weight.device
    ):
        return cache[4], cache[5]
    from losses import quad_rbf_weight_h2

    w2 = quad_rbf_weight_h2(weight, target_dtype).detach()
    w_proj = weight.detach()
    if w_proj.dtype != target_dtype:
        w_proj = w_proj.to(dtype=target_dtype)
    w_cat = torch.cat((w_proj, w2), dim=-1).contiguous()
    raw._kl_cached_w2 = (w_ptr, w_ver, w_mut, target_dtype, w2, w_cat)
    return w2, w_cat


def _build_frozen_ref_model_from_ckpt(
    ckpt_path: str | Path,
    *,
    device: torch.device,
    strict_load: bool = False,
    engram_dropout: float = 0.0,
    cfg_override: Optional[dict[str, Any]] = None,
    loop_max: Optional[int] = None,
    args: Optional[argparse.Namespace] = None,
    ref_dtype: Optional[torch.dtype] = None,
) -> torch.nn.Module:
    payload = _safe_torch_load(Path(ckpt_path), map_location="cpu", strict=strict_load)
    # Default to the reference checkpoint's OWN config (not the student's
    # effective config) so CLI overrides on the student are never forced onto
    # the frozen reference. Callers may still pass cfg_override explicitly.
    cfg = ModelConfig.from_dict(
        cfg_override if cfg_override is not None else payload["config"]
    )
    cfg.engram_dropout = float(engram_dropout)
    if args is not None:
        if hasattr(args, "sdpa_backend"):
            cfg.sdpa_backend = str(args.sdpa_backend)
        if hasattr(args, "no_fused_ops"):
            cfg.use_fused_ops = not bool(args.no_fused_ops)
    ref = build_model(cfg, load_canon_from_tokenizer=False)
    ref_sd = _strip_optional_unused_aux_keys(
        ref, cfg, _strip_wrapper_prefixes(dict(payload["model_state_dict"]))
    )
    ref.load_state_dict(ref_sd, strict=True)
    if loop_max is not None and bool(getattr(cfg, "is_looped", False)):
        ref_prev_max = (
            int(cfg.max_trained_loops)
            if int(getattr(cfg, "max_trained_loops", 0) or 0) > 0
            else int(getattr(cfg, "default_num_loops", 1))
        )
        if int(loop_max) > ref_prev_max:
            _extend_loop_slots_on_model(ref, cfg, ref_prev_max, int(loop_max))
    ref.set_grad_checkpointing("none")
    if args is not None:
        if hasattr(args, "sdpa_backend"):
            ref.set_sdpa_backend(str(args.sdpa_backend))
        if hasattr(args, "no_fused_ops"):
            ref.set_fused_ops(not bool(args.no_fused_ops))
    ref_eng = getattr(ref, "engram_table", None)
    if ref_eng is not None and hasattr(ref_eng, "set_ema_update_active"):
        ref_eng.set_ema_update_active(False)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.to(device=device, dtype=torch.float32)
    eff_ref_dtype = (
        ref_dtype
        if (ref_dtype in (torch.bfloat16, torch.float16) and device.type == "cuda")
        else torch.float32
    )
    if eff_ref_dtype in (torch.bfloat16, torch.float16):
        _selective_cast_ref_weights_(ref, eff_ref_dtype)
    ref._kl_compute_dtype = eff_ref_dtype
    if getattr(ref, "quad_c_det", None) is not None and hasattr(ref, "tok_emb"):
        _get_cached_ref_quad_w2(ref, ref.tok_emb.weight.detach(), eff_ref_dtype)
    return ref


def _build_frozen_ref_model_from_ckpt_state(
    model: torch.nn.Module,
    cfg: ModelConfig,
    *,
    device: torch.device,
    engram_dropout: float = 0.0,
) -> torch.nn.Module:
    ref_cfg = ModelConfig.from_dict(cfg.to_dict())
    ref_cfg.engram_dropout = float(engram_dropout)
    ref = build_model(ref_cfg, load_canon_from_tokenizer=False)
    ref.load_state_dict(unwrap_model(model).state_dict(), strict=True)
    ref.set_grad_checkpointing("none")
    ref_eng = getattr(ref, "engram_table", None)
    if ref_eng is not None and hasattr(ref_eng, "set_ema_update_active"):
        ref_eng.set_ema_update_active(False)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.to(device=device, dtype=torch.float32)
    return ref


def _chunked_teacher_topk_logprobs(
    ref_model: torch.nn.Module,
    hidden: torch.Tensor,
    quad_hidden: Optional[torch.Tensor],
    valid_mask: torch.Tensor,
    top_k: int,
    *,
    chunk_size: int = 1024,
    compute_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return full-shape `(topk_idx, topk_logprobs)` over valid positions of `hidden`.

    Teacher logprobs are full-softmax log-probabilities at T=1 (suitable for
    `chunked_topk_kd_loss(..., tail_bucket=True, temperature=1.0)`).
    Caches `ref_w2` on `ref_model` and uses `extract_teacher_logits._fused_topk_and_lse`
    with BF16 chunked logits (cs<=512) when BF16/FP16 is active to avoid materializing
    multi-GB FP32 full-vocab logits (P1-13).
    """
    raw = unwrap_model(ref_model)
    B, T, D = hidden.shape
    K = max(1, min(int(top_k), int(raw.tok_emb.weight.shape[0])))
    out_idx = torch.zeros((B, T, K), dtype=torch.long, device=hidden.device)
    out_lp = torch.zeros((B, T, K), dtype=torch.float32, device=hidden.device)
    valid = valid_mask.to(device=hidden.device, dtype=torch.bool)
    if not bool(valid.any()):
        return out_idx, out_lp
    hs = hidden.reshape(-1, D)[valid.reshape(-1)]
    qs = (
        quad_hidden.reshape(-1, quad_hidden.shape[-1])[valid.reshape(-1)]
        if quad_hidden is not None
        else None
    )
    weight = raw.tok_emb.weight.detach()
    bias = getattr(raw, "vocab_bias", None)
    bias = bias.detach() if bias is not None else None
    c_det = None
    if qs is not None and getattr(raw, "quad_c_det", None) is not None:
        if hasattr(raw, "_bounded_c_det"):
            c_det = raw._bounded_c_det(torch.float32).detach()
        else:
            c_det = raw.quad_c_det.detach().float().clamp(0.0, 1.0)

    if compute_dtype is not None:
        proj_dtype = compute_dtype
    else:
        cached_dt = getattr(raw, "_kl_compute_dtype", None)
        if cached_dt in (torch.bfloat16, torch.float16):
            proj_dtype = cached_dt
        elif hs.is_cuda and weight.dtype in (torch.bfloat16, torch.float16):
            proj_dtype = weight.dtype
        elif hs.is_cuda and hs.dtype in (torch.bfloat16, torch.float16):
            proj_dtype = hs.dtype
        else:
            proj_dtype = torch.float32

    w2 = None
    w_cat = None
    if qs is not None and c_det is not None:
        w2, w_cat = _get_cached_ref_quad_w2(raw, weight, proj_dtype)

    try:
        from extract_teacher_logits import _fused_topk_and_lse
    except Exception:
        _fused_topk_and_lse = None

    n = hs.shape[0]
    max_cs = 512 if proj_dtype in (torch.bfloat16, torch.float16) else int(chunk_size)
    cs = max(1, min(int(chunk_size), max_cs, n))
    idx_all = torch.empty((n, K), dtype=torch.long, device=hidden.device)
    lp_all = torch.empty((n, K), dtype=torch.float32, device=hidden.device)
    with torch.no_grad(), torch.amp.autocast(
        device_type=hs.device.type, enabled=False
    ):
        w_proj = weight if weight.dtype == proj_dtype else weight.to(dtype=proj_dtype)
        b_proj = (
            (bias if bias.dtype == proj_dtype else bias.to(dtype=proj_dtype))
            if bias is not None
            else None
        )
        c_det_f = float(c_det) if c_det is not None else 0.0
        for start in range(0, n, cs):
            end = min(start + cs, n)
            hs_c = hs[start:end]
            if hs_c.dtype != proj_dtype:
                hs_c = hs_c.to(dtype=proj_dtype)
            if qs is not None and w_cat is not None and c_det is not None:
                qs_scaled = (qs[start:end].float() * c_det_f).to(dtype=proj_dtype)
                h_cat = torch.cat((hs_c, qs_scaled), dim=-1)
                logits_c = torch.nn.functional.linear(h_cat, w_cat, b_proj)
            else:
                logits_c = torch.nn.functional.linear(hs_c, w_proj, b_proj)
            if _fused_topk_and_lse is not None:
                vals_f32, idx_i32, lse_1, _ = _fused_topk_and_lse(
                    logits_c, K, return_logz=False
                )
                idx_all[start:end] = idx_i32.to(dtype=torch.long)
                lp_all[start:end] = vals_f32.float() - lse_1.float()
            else:
                logits_f = logits_c.float()
                lse = torch.logsumexp(logits_f, dim=-1, keepdim=True)
                vals, idxs = torch.topk(logits_f, k=K, dim=-1)
                idx_all[start:end] = idxs
                lp_all[start:end] = vals - lse
    out_idx[valid] = idx_all
    out_lp[valid] = lp_all
    return out_idx, out_lp


def compute_kl_anchor_loss(
    model: torch.nn.Module,
    ref_model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    student_hidden: torch.Tensor,
    student_quad_hidden: Optional[torch.Tensor],
    *,
    num_loops: Optional[int] = None,
    top_k: int = 32,
    mode: str = "forward",
    chunk_size: int = 1024,
    device: Optional[torch.device] = None,
    doc_boundary_token_ids: Optional[tuple[int, ...]] = None,
    attention_mask: Optional[torch.Tensor] = None,
    exclude_special_tokens: bool = False,
    exclude_special_token_ids: Optional[Iterable[int]] = None,
    compute_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Functional top-K KL anchor from a frozen reference model (B1 KL-SFT).

    Runs the frozen reference on the same tokens, extracts top-K full-softmax
    teacher logprobs at T=1, and returns a pure KL (alpha=1.0, no CE) against the
    student's final exit projection.
    """
    from losses import chunked_topk_kd_loss

    raw_student = unwrap_model(model)
    raw_ref = unwrap_model(ref_model)
    # P0-11: chunked_topk_kd_loss does not support TieredQuadHead's head_shortlist;
    # fail closed instead of silently dropping the shortlist residual.
    if (
        getattr(raw_student, "head_shortlist", None) is not None
        or getattr(raw_ref, "head_shortlist", None) is not None
    ):
        raise NotImplementedError(
            "TieredQuadHead (head_shortlist) is not yet supported by SFT KL anchor "
            "(chunked_topk_kd_loss); refusing to silently drop head_shortlist residual."
        )
    dev = x.device if device is None else device
    exclude_ids: set[int] = set()
    if exclude_special_token_ids is not None:
        exclude_ids = {int(t) for t in exclude_special_token_ids}
    elif exclude_special_tokens:
        exclude_ids = {
            int(QWEN_IM_END_TOKEN_ID),
            int(QWEN_IM_START_TOKEN_ID),
            int(QWEN_EOT_TOKEN_ID),
        }
    ref_compute_dtype = (
        compute_dtype
        if compute_dtype is not None
        else getattr(raw_ref, "_kl_compute_dtype", None)
    )
    use_ref_amp = (
        dev.type == "cuda"
        and ref_compute_dtype in (torch.bfloat16, torch.float16)
    )
    ref_amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=ref_compute_dtype)
        if use_ref_amp
        else nullcontext()
    )
    with torch.no_grad():
        kw: dict[str, Any] = {
            "return_logits": False,
            "return_final_hidden": True,
        }
        ref_params = inspect.signature(raw_ref.forward).parameters
        if num_loops is not None and "num_loops" in ref_params:
            kw["num_loops"] = int(num_loops)
        if doc_boundary_token_ids is not None and "doc_boundary_token_ids" in ref_params:
            kw["doc_boundary_token_ids"] = doc_boundary_token_ids
        if attention_mask is not None and "attention_mask" in ref_params:
            kw["attention_mask"] = attention_mask
        with ref_amp_ctx:
            ref_out = ref_model(x, **kw)
        if ref_out.final_hidden is None:
            raise ValueError("KL anchor reference model did not return final_hidden")
        valid = y != -100
        if exclude_ids:
            excluded = torch.zeros_like(valid)
            for tid in exclude_ids:
                excluded |= y == int(tid)
            valid = valid & ~excluded
        t_idx, t_lp = _chunked_teacher_topk_logprobs(
            raw_ref,
            ref_out.final_hidden,
            getattr(ref_out, "final_quad_hidden", None),
            valid,
            int(top_k),
            chunk_size=int(chunk_size),
            compute_dtype=ref_compute_dtype,
        )
    kl_mode = str(mode).lower()
    if kl_mode not in ("forward", "reverse", "jsd"):
        raise ValueError(
            f"--kl-anchor-mode must be one of forward|reverse|jsd, got {mode!r}"
        )
    student_bias = getattr(raw_student, "vocab_bias", None)
    student_q = student_quad_hidden
    student_c = None
    if student_q is not None and getattr(raw_student, "quad_c_det", None) is not None:
        if hasattr(raw_student, "_bounded_c_det"):
            student_c = raw_student._bounded_c_det(torch.float32)
        else:
            student_c = raw_student.quad_c_det.float().clamp(0.0, 1.0)
    total, _kl, _ce = chunked_topk_kd_loss(
        student_hidden,
        raw_student.tok_emb.weight,
        t_idx,
        t_lp,
        targets=y,
        temperature=1.0,
        alpha=1.0,
        chunk_size=int(chunk_size),
        ignore_index=-100,
        kl_mask=valid,
        tail_bucket=True,
        teacher_logZ=None,
        kl_mode=kl_mode,
        backend="auto",
        bias=student_bias,
        quad_emb=student_q,
        weight_h2=None,
        c_det=student_c,
        z_loss_weight=0.0,
    )
    return total.clamp(min=0.0)


def _completion_logprobs_from_model(
    model: torch.nn.Module,
    prompt_ids: list[int],
    comp_ids: list[int],
    *,
    num_loops: Optional[int] = None,
    temperature: float = 1.0,
    logprob_chunk_size: int = 128,
) -> torch.Tensor:
    """Per-token completion logprobs for one sequence, grad-enabled (preferences).

    Uses `losses.fused_linear_logprob` so the 248,320-vocab projection never
    materializes/chains full `[chunk, V]` logits across the whole completion;
    backward streams O(chunk_size * V) transient memory per chunk.
    """
    if not comp_ids:
        return torch.zeros((0,), dtype=torch.float32)
    raw = unwrap_model(model)
    p_len = len(prompt_ids)
    c_len = len(comp_ids)
    full_ids = list(prompt_ids) + list(comp_ids)
    fwd_params = inspect.signature(raw.forward).parameters
    dev = next(raw.parameters()).device
    x = torch.tensor(full_ids[:-1], dtype=torch.long, device=dev).unsqueeze(0)
    y_c = torch.tensor(comp_ids, dtype=torch.long, device=dev)
    temp_f = float(temperature) if (temperature and float(temperature) > 0.0) else 1.0
    cs = max(1, min(int(logprob_chunk_size), 128))
    has_shortlist = getattr(raw, "head_shortlist", None) is not None
    _supports_normed_h = "final_normed_hidden" in getattr(
        ModelOutput, "__dataclass_fields__", {}
    )
    if has_shortlist and (not _supports_normed_h or not hasattr(raw, "_project_logits_from_emb")):
        kw_full: dict[str, Any] = {"return_logits": True}
        if num_loops is not None and "num_loops" in fwd_params:
            kw_full["num_loops"] = int(num_loops)
        out_full = model(x, **kw_full)
        if out_full.logits is None:
            raise ValueError("Model did not return logits for TieredQuadHead preference logprobs")
        logits_c = out_full.logits[0, p_len - 1 : p_len - 1 + c_len, :].float()
        if temp_f != 1.0:
            logits_c = logits_c / temp_f
        return -torch.nn.functional.cross_entropy(
            logits_c, y_c, ignore_index=-100, reduction="none"
        )
    kw: dict[str, Any] = {"return_logits": False, "return_final_hidden": True}
    if num_loops is not None and "num_loops" in fwd_params:
        kw["num_loops"] = int(num_loops)
    out = model(x, **kw)
    if out.final_hidden is None:
        raise ValueError("Model did not return final_hidden for preference logprobs")
    h_c = out.final_hidden[0, p_len - 1 : p_len - 1 + c_len, :]
    q_full = getattr(out, "final_quad_hidden", None)
    q_c = q_full[0, p_len - 1 : p_len - 1 + c_len, :] if q_full is not None else None
    use_quad = (
        q_c is not None
        and bool(getattr(raw, "use_quad_rbf_head", False))
        and getattr(raw, "quad_c_det", None) is not None
    )
    if has_shortlist:
        n_full = getattr(out, "final_normed_hidden", None)
        if n_full is None:
            kw_full = {"return_logits": True}
            if num_loops is not None and "num_loops" in fwd_params:
                kw_full["num_loops"] = int(num_loops)
            out_full = model(x, **kw_full)
            logits_c = out_full.logits[0, p_len - 1 : p_len - 1 + c_len, :].float()
            if temp_f != 1.0:
                logits_c = logits_c / temp_f
            return -torch.nn.functional.cross_entropy(
                logits_c, y_c, ignore_index=-100, reduction="none"
            )
        n_c = n_full[0, p_len - 1 : p_len - 1 + c_len, :]
        lp_chunks: list[torch.Tensor] = []
        for start in range(0, c_len, cs):
            end = min(start + cs, c_len)
            logits_c = raw._project_logits_from_emb(
                h_c[start:end],
                q_c[start:end] if (use_quad and q_c is not None) else None,
                normed_h=n_c[start:end],
            ).float()
            if temp_f != 1.0:
                logits_c = logits_c / temp_f
            lp_chunks.append(
                -torch.nn.functional.cross_entropy(
                    logits_c, y_c[start:end], ignore_index=-100, reduction="none"
                )
            )
        return torch.cat(lp_chunks, dim=0)
    from losses import fused_linear_logprob

    weight = raw.tok_emb.weight
    bias = getattr(raw, "vocab_bias", None)
    c_det = raw._bounded_c_det(h_c.dtype) if use_quad else None
    return fused_linear_logprob(
        h_c.contiguous(),
        weight,
        y_c,
        bias=bias,
        quad_hidden=q_c.contiguous() if use_quad else None,
        c_det=c_det,
        temperature=temp_f,
        ignore_index=-100,
        return_entropy=False,
        backend="auto",
        chunk_size=cs,
    )


def dpo_loss(
    policy_lp_w: torch.Tensor | float,
    policy_lp_l: torch.Tensor | float,
    ref_lp_w: torch.Tensor | float,
    ref_lp_l: torch.Tensor | float,
    *,
    beta: float = 0.1,
) -> torch.Tensor:
    """DPO loss: -logsigmoid(beta * ((lp_pi_w - lp_ref_w) - (lp_pi_l - lp_ref_l)))."""
    if not isinstance(policy_lp_w, torch.Tensor):
        dev = torch.device("cpu")
        policy_lp_w = torch.tensor(float(policy_lp_w), dtype=torch.float32, device=dev)
    dev = policy_lp_w.device
    def _t(v):
        return v if isinstance(v, torch.Tensor) else torch.tensor(float(v), dtype=torch.float32, device=dev)
    margin = (policy_lp_w - _t(ref_lp_w)) - (_t(policy_lp_l) - _t(ref_lp_l))
    return -torch.nn.functional.logsigmoid(float(beta) * margin)


def simpo_loss(
    policy_lp_w: torch.Tensor | float,
    policy_lp_l: torch.Tensor | float,
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
    chosen_len: Optional[int | torch.Tensor] = None,
    rejected_len: Optional[int | torch.Tensor] = None,
    sft_weight: float = 0.0,
) -> torch.Tensor:
    """SimPO loss on sequence logprobs (length-normalized when lengths are given)."""
    if not isinstance(policy_lp_w, torch.Tensor):
        policy_lp_w = torch.tensor(float(policy_lp_w), dtype=torch.float32)
    dev = policy_lp_w.device
    def _t(v):
        return v if isinstance(v, torch.Tensor) else torch.tensor(float(v), dtype=torch.float32, device=dev)
    w = _t(policy_lp_w)
    l = _t(policy_lp_l)
    if chosen_len is not None:
        w = w / float(chosen_len)
    if rejected_len is not None:
        l = l / float(rejected_len)
    loss = -torch.nn.functional.logsigmoid(float(beta) * (w - l) - float(gamma))
    if float(sft_weight) > 0.0:
        loss = loss + float(sft_weight) * (-w)
    return loss


def orpo_loss(
    policy_lp_w: torch.Tensor | float,
    policy_lp_l: torch.Tensor | float,
    *,
    beta: float = 0.1,
    sft_weight: float = 1.0,
    pref_weight: float = 0.1,
    chosen_len: Optional[int | torch.Tensor] = None,
    rejected_len: Optional[int | torch.Tensor] = None,
) -> torch.Tensor:
    """ORPO loss: `sft_weight * SFT(chosen) - pref_weight * logsigmoid(beta*(odds_w-odds_l))`.

    `odds_x = log(p_x / (1 - p_x))` on the length-normalized chosen/rejected
    log-likelihood (`mean logp` when lengths are supplied). `sft_weight` is the
    SFT term coefficient (`--pref-sft-weight`); `pref_weight` is the paper lambda.
    """
    if not isinstance(policy_lp_w, torch.Tensor):
        policy_lp_w = torch.tensor(float(policy_lp_w), dtype=torch.float32)
    dev = policy_lp_w.device
    def _t(v):
        return v if isinstance(v, torch.Tensor) else torch.tensor(float(v), dtype=torch.float32, device=dev)
    w = _t(policy_lp_w)
    l = _t(policy_lp_l)
    if chosen_len is not None:
        w = w / float(chosen_len)
    if rejected_len is not None:
        l = l / float(rejected_len)
    eps = 1e-6
    w_logp = torch.clamp(w, max=-eps)
    l_logp = torch.clamp(l, max=-eps)
    odds_w = w_logp - torch.log(torch.clamp(1.0 - torch.exp(w_logp), min=eps))
    odds_l = l_logp - torch.log(torch.clamp(1.0 - torch.exp(l_logp), min=eps))
    pref_term = -torch.nn.functional.logsigmoid(float(beta) * (odds_w - odds_l))
    return float(sft_weight) * (-w) + float(pref_weight) * pref_term


def _assistant_text_from_pref_field(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict) and "content" in val:
        return str(val["content"]).strip()
    if isinstance(val, list):
        for item in reversed(val):
            if isinstance(item, dict) and str(item.get("role", "")).strip().lower() == "assistant":
                return str(item.get("content", "")).strip()
        if val and isinstance(val[-1], dict):
            return str(val[-1].get("content", "")).strip()
        if val and isinstance(val[-1], str):
            return val[-1].strip()
        return "".join(str(x) for x in val).strip()
    return str(val).strip()


def encode_preference_record(
    record: dict[str, Any],
    tokenizer,
    *,
    im_start_id: Optional[int] = None,
    im_end_id: Optional[int] = None,
    newline_ids: Optional[list[int]] = None,
    role_header_cache: Optional[dict[str, list[int]]] = None,
    max_seq_len: int = 1024,
) -> Optional[dict[str, Any]]:
    """Encode a preference row into prompt/chosen/rejected token id lists.

    Supports `prompt` (string or message list) + `chosen`/`rejected` (strings,
    messages, or {content} dicts), or `messages` + chosen/rejected content.
    """
    if not isinstance(record, dict):
        return None
    chosen_text = _assistant_text_from_pref_field(record.get("chosen"))
    rejected_text = _assistant_text_from_pref_field(record.get("rejected"))
    if not chosen_text or not rejected_text:
        return None
    if im_start_id is None:
        im_start_id = _resolve_special_id(tokenizer, "<|im_start|>", QWEN_IM_START_TOKEN_ID)
    if im_end_id is None:
        im_end_id = _resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID)
    if newline_ids is None:
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    prompt_field = record.get("prompt")
    if isinstance(prompt_field, list):
        prompt_msgs = []
        for m in prompt_field:
            if isinstance(m, dict) and str(m.get("content", "")).strip():
                role = str(m.get("role", "user")).strip().lower() or "user"
                prompt_msgs.append({
                    "role": role,
                    "content": str(m.get("content", "")),
                })
    elif isinstance(record.get("messages"), list) and any(
        isinstance(m, dict) and str(m.get("content", "")).strip()
        for m in record["messages"]
    ):
        prompt_msgs = []
        for m in record["messages"]:
            if isinstance(m, dict) and str(m.get("content", "")).strip():
                role = str(m.get("role", "user")).strip().lower()
                if not role:
                    role = "user"
                prompt_msgs.append({"role": role, "content": str(m.get("content", ""))})
        # Preserve full multi-turn history (including earlier assistant turns).
        # Only drop a trailing assistant message that duplicates the inline
        # chosen/rejected completion rather than being conversation history.
        if prompt_msgs and prompt_msgs[-1]["role"] == "assistant":
            last_txt = prompt_msgs[-1]["content"].strip()
            if last_txt in (chosen_text, rejected_text):
                prompt_msgs = prompt_msgs[:-1]
    elif isinstance(prompt_field, str) and prompt_field.strip():
        prompt_msgs = [{"role": "user", "content": prompt_field}]
    else:
        prompt_msgs = []
    if not prompt_msgs:
        return None
    # Append the assistant role header: `<|im_start|>assistant\n`.
    cache = role_header_cache or {}
    header = cache.get("assistant")
    if header is None:
        header = [im_start_id] + tokenizer.encode("assistant\n", add_special_tokens=False)
        cache["assistant"] = header
    if role_header_cache is not None:
        role_header_cache["assistant"] = header

    def _encode_prompt(msgs: list[dict[str, str]]) -> list[int]:
        ids, _ = format_chatml_with_mask(
            msgs,
            tokenizer,
            im_start_id=im_start_id,
            im_end_id=im_end_id,
            newline_ids=newline_ids,
            role_header_cache=role_header_cache,
            assistant_only=True,
        )
        return ids + list(header)

    max_total = max(2, int(max_seq_len) + 1)
    # Bound the prompt BEFORE truncating completions: at least 2 tokens
    # (one content token + closing <|im_end|>) must remain for each completion.
    max_prompt_tokens = max(1, max_total - 2)
    prompt_ids = _encode_prompt(prompt_msgs)
    while len(prompt_ids) > max_prompt_tokens and len(prompt_msgs) > 1:
        keep_system = str(prompt_msgs[0].get("role", "")).strip().lower() == "system"
        drop_idx = 1 if keep_system and len(prompt_msgs) > 1 else 0
        prompt_msgs = prompt_msgs[:drop_idx] + prompt_msgs[drop_idx + 1 :]
        prompt_ids = _encode_prompt(prompt_msgs)
    if len(prompt_ids) > max_prompt_tokens:
        if max_prompt_tokens > len(header):
            hist = prompt_ids[: len(prompt_ids) - len(header)]
            keep_hist = max_prompt_tokens - len(header)
            prompt_ids = hist[-keep_hist:] + list(header)
        else:
            prompt_ids = prompt_ids[-max_prompt_tokens:]
    prompt_ids = list(prompt_ids)

    def _enc_comp(text: str) -> list[int]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids = [t for t in ids if t != im_start_id and t != im_end_id]
        ids = ids + [im_end_id]
        if newline_ids:
            # completion prediction stops before the trailing newline; supervise
            # up to and including <|im_end|> (chat contract).
            pass
        return ids

    chosen_ids = _enc_comp(chosen_text)
    rejected_ids = _enc_comp(rejected_text)
    room = max(1, max_total - len(prompt_ids))
    for name in ("chosen_ids", "rejected_ids"):
        comp = chosen_ids if name == "chosen_ids" else rejected_ids
        if len(comp) > room:
            keep = room
            # Keep the closing im_end at the tail of the truncated completion.
            comp = comp[: keep - 1] + [im_end_id]
            if name == "chosen_ids":
                chosen_ids = comp
            else:
                rejected_ids = comp
    if max(1, len(prompt_ids)) + min(len(chosen_ids), len(rejected_ids)) < 2:
        return None
    return {
        "prompt_ids": list(prompt_ids),
        "chosen_ids": list(chosen_ids),
        "rejected_ids": list(rejected_ids),
    }


class PreferencePairStream:
    """Resumable preference-pair stream over a JSONL file (DPO/SimPO/ORPO)."""

    def __init__(
        self,
        tokenizer,
        jsonl_path: str,
        *,
        seq_len: int,
        batch_size: int,
        grad_accum: int = 1,
        seed: int = 42,
    ) -> None:
        if not jsonl_path:
            raise ValueError("--pref-mode requires --sft-data pointing at a preference JSONL")
        self.tokenizer = tokenizer
        self.jsonl_path = jsonl_path
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.grad_accum = max(1, int(grad_accum))
        self.seed = int(seed)
        self.pack = False
        self.batches_yielded = 0
        self.epoch = 0
        self.real_tokens_yielded = 0
        p = Path(jsonl_path)
        records: list[dict[str, Any]] = []
        if not p.is_file():
            raise FileNotFoundError(f"preference JSONL not found: {jsonl_path}")
        with p.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as err:
                    raise ValueError(f"{p}:{lineno}: invalid JSON: {err}") from err
                if isinstance(rec, dict):
                    records.append(rec)
        if not records:
            raise ValueError(f"No preference records found in {p}")
        self._records = records
        self._im_start_id = _resolve_special_id(tokenizer, "<|im_start|>", QWEN_IM_START_TOKEN_ID)
        self._im_end_id = _resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID)
        self._newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        self._role_header_cache: dict[str, list[int]] = {}
        self._iter: Optional[Iterator[dict[str, Any]]] = None
        self._last_consumed_state: dict[str, Any] = self._make_state(0, 0, 0, 0)
        self._reset_iter()

    def _make_state(self, batches: int, epoch: int, real_tokens: int, seed: int) -> dict[str, Any]:
        return {
            "batches_yielded": int(batches),
            "seed": int(seed),
            "epoch": int(epoch),
            "pack": False,
            "real_tokens_yielded": int(real_tokens),
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "grad_accum": self.grad_accum,
        }

    def _reset_iter(self) -> None:
        def _gen() -> Iterator[dict[str, Any]]:
            rng = random.Random(self.seed + self.epoch)
            idxs = list(range(len(self._records)))
            rng.shuffle(idxs)
            for i in idxs:
                enc = encode_preference_record(
                    self._records[i],
                    self.tokenizer,
                    im_start_id=self._im_start_id,
                    im_end_id=self._im_end_id,
                    newline_ids=self._newline_ids,
                    role_header_cache=self._role_header_cache,
                    max_seq_len=self.seq_len,
                )
                if enc is not None:
                    yield enc

        self._iter = _gen()

    def _next_pair(self) -> dict[str, Any]:
        assert self._iter is not None
        try:
            return next(self._iter)
        except StopIteration:
            self.epoch += 1
            self._reset_iter()
            try:
                return next(self._iter)
            except StopIteration as err:
                raise ValueError("preference stream yielded zero usable pairs") from err

    def _produce_batch(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        batch: list[dict[str, Any]] = []
        for _ in range(self.batch_size):
            pair = self._next_pair()
            batch.append(pair)
            self.real_tokens_yielded += len(pair["chosen_ids"]) + len(pair["rejected_ids"])
        self.batches_yielded += 1
        snap = self._make_state(
            self.batches_yielded, self.epoch, self.real_tokens_yielded, self.seed
        )
        self._last_consumed_state = snap
        return batch, dict(snap)

    def next_batch_with_state(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return self._produce_batch()

    def next_batch(self) -> list[dict[str, Any]]:
        batch, _ = self.next_batch_with_state()
        return batch

    def state_dict(self) -> dict[str, Any]:
        return dict(self._last_consumed_state)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for key, expected in (
            ("batch_size", self.batch_size),
            ("seq_len", self.seq_len),
            ("grad_accum", self.grad_accum),
        ):
            if key not in state:
                warnings.warn(
                    f"[sft-warn] resume preference data_state is missing {key!r} "
                    f"(legacy checkpoint); assuming current {key}={expected}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            elif int(state[key]) != int(expected):
                raise ValueError(
                    f"resume data_state {key}={state[key]} does not match current "
                    f"{key}={expected}"
                )
        target_batches = int(state.get("batches_yielded", 0))
        if "seed" in state:
            self.seed = int(state["seed"])
        self.epoch = 0
        # state may contain epoch; fast-forward reproduces it deterministically.
        saved_epoch = int(state.get("epoch", 0))
        self.batches_yielded = 0
        self.real_tokens_yielded = 0
        self._reset_iter()
        for _ in range(target_batches):
            for _ in range(self.batch_size):
                pair = self._next_pair()
                self.real_tokens_yielded += len(pair["chosen_ids"]) + len(pair["rejected_ids"])
            self.batches_yielded += 1
        if "real_tokens_yielded" in state:
            self.real_tokens_yielded = int(state["real_tokens_yielded"])
        if target_batches == 0 and saved_epoch > 0:
            self.epoch = saved_epoch
            self._reset_iter()
        self._last_consumed_state = self._make_state(
            self.batches_yielded, self.epoch, self.real_tokens_yielded, self.seed
        )

    def close(self) -> None:
        self._iter = None

    def estimate_real_tokens_per_pair(
        self,
        max_samples: int = 8192,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """Estimate mean chosen+rejected real tokens per valid preference pair."""
        rng = random.Random(self.seed if seed is None else int(seed))
        records = self._records
        if max_samples <= 0 or max_samples >= len(records):
            sample = list(records)
            full_dataset = True
        else:
            sample = rng.sample(list(records), max_samples)
            full_dataset = False
        cache: dict[str, list[int]] = {}
        total = 0
        valid = 0
        for rec in sample:
            enc = encode_preference_record(
                rec,
                self.tokenizer,
                im_start_id=self._im_start_id,
                im_end_id=self._im_end_id,
                newline_ids=self._newline_ids,
                role_header_cache=cache,
                max_seq_len=self.seq_len,
            )
            if enc is None:
                continue
            total += len(enc["chosen_ids"]) + len(enc["rejected_ids"])
            valid += 1
        return {
            "mean_real_tokens_per_pair": (float(total) / float(valid) if valid else 0.0),
            "n_records_scanned": len(sample),
            "n_valid": valid,
            "full_dataset": full_dataset,
        }


class _IdentityPrefetcher:
    """Minimal prefetcher adapter for non-tensor (preference) batch streams."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream

    def next_batch(self) -> Any:
        if hasattr(self.stream, "next_batch_with_state"):
            batch, st = self.stream.next_batch_with_state()
            self._last = st
            return batch
        return self.stream.next_batch()

    def state_dict(self) -> dict[str, Any]:
        return self.stream.state_dict()

    def close(self) -> None:
        if hasattr(self.stream, "close"):
            self.stream.close()


def init_ema_shadow(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Clone active parameters into an fp32 online EMA shadow."""
    raw = unwrap_model(model)
    shadow: dict[str, torch.Tensor] = {}
    for raw_name, p in raw.named_parameters():
        if p.requires_grad:
            shadow[raw_name] = p.detach().to(dtype=torch.float32).clone()
    return shadow


@torch.no_grad()
def update_ema_shadow(
    shadow: dict[str, torch.Tensor],
    model: torch.nn.Module,
    decay: float,
    *,
    skip: Optional[torch.Tensor] = None,
) -> None:
    d = float(decay)
    if not (0.0 <= d < 1.0):
        raise ValueError(f"ema_decay must be in [0, 1), got {decay}")
    raw = unwrap_model(model)
    skip_b: Optional[torch.Tensor] = None
    if skip is not None:
        skip_b = skip.detach().to(dtype=torch.bool).reshape(())
    for raw_name, p in raw.named_parameters():
        s = shadow.get(raw_name)
        if s is None or not p.requires_grad:
            continue
        p_f = p.detach().to(device=s.device, dtype=torch.float32)
        if skip_b is not None:
            sb = skip_b.to(device=s.device)
            updated = s * d + p_f * (1.0 - d)
            s.copy_(torch.where(sb, s, updated))
        else:
            s.mul_(d).add_(p_f, alpha=1.0 - d)


def save_ema_state(shadow: Optional[dict[str, torch.Tensor]]) -> Optional[dict[str, torch.Tensor]]:
    if shadow is None:
        return None
    return {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in shadow.items()}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3 SFT trainer (Qwen 3.6 ChatML)")
    p.add_argument("--ckpt", type=str, default="", help="Starting checkpoint .pt (pretrain or KD)")
    p.add_argument(
        "--variant",
        type=str,
        default="looped_engram_50m",
        choices=[
            "plain_50m",
            "looped_50m",
            "looped_engram_50m",
            "looped_engram_50m_v15",
            "looped_engram_100m_v2b",
            "looped_engram_100m_v2c",
            "looped_engram_50m_v4",
            "looped_engram_100m_v4",
            "looped_engram_50m_v5",
            "looped_engram_50m_v5_iso576",
            "looped_engram_50m_v5_maxcap_49k",
            "looped_engram_50m_v5_maxcap_32k",
            "looped_engram_100m_v5",
        ],
    )
    p.add_argument("--out-dir", type=str, default="runs/sft")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument(
        "--preset",
        type=str,
        default="default",
        choices=["default", "math-100m", "chat-40m", "stage3a", "stage3b"],
        help=(
            "SFT training preset ('math-100m': 100M tok WSD + curriculum loops; "
            "'chat-40m': 40M tok WSD + 1.5e-5 LR + uniform 4..8 loops for balanced chat+reasoning; "
            "'stage3a': 60M tok general-instruct WSD, 1.5e-5 LR, uniform R=4..8; "
            "'stage3b': 80M tok distilled-reasoning WSD, 1e-5 LR, high_weighted R=4..8)"
        ),
    )
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=0)

    # Data
    p.add_argument("--sft-data", type=str, default="", help="Local JSONL path (uses HF dataset if empty)")
    p.add_argument("--hf-dataset", type=str, default="HuggingFaceTB/smoltalk")
    p.add_argument("--hf-config", type=str, default="all")
    p.add_argument("--hf-split", type=str, default="train")
    p.add_argument("--prefetch-batches", type=int, default=4)
    p.add_argument(
        "--pad-multiple",
        type=int,
        default=64,
        help="No-pack dynamic padding: round each sequence up to a multiple of this many tokens "
             "instead of padding everything to --seq-len (default 64; 0 or 1 restores legacy "
             "fixed-length padding). Real-token accounting is unaffected.",
    )
    p.add_argument(
        "--bucket-window-mult",
        type=int,
        default=8,
        help="Length-bucketed batching: buffer batch_size * this many conversations per megabatch, "
             "sort by length into length-homogeneous micro-batches, and shuffle the micro-batch "
             "order (default 8; <=1 disables grouping but keeps per-sequence rounded padding).",
    )

    # Optimization
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon"])
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--muon-lr", type=float, default=2e-4)
    p.add_argument("--muon-wd", type=float, default=0.01)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--lr-schedule", type=str, default=None, choices=["wsd", "cosine"])
    p.add_argument(
        "--wsd-decay-shape",
        type=str,
        default="linear",
        choices=["linear", "cosine"],
        help="Decay shape for WSD schedule (default: linear)",
    )
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help=(
            "AdamW weight decay for SFT (default 0.0 per the NICHE SFT spec, "
            "docs/NICHE_RESEARCH_SWARM_3RUNS.md: SFT should not decay weights toward "
            "zero; pass --weight-decay 0.01 to restore the old default)"
        ),
    )
    p.add_argument(
        "--engram-lr-mult",
        type=float,
        default=0.0,
        help="Engram table LR multiplier during SFT (default: 0.0 freezes Engram to prevent forgetting)",
    )
    p.add_argument(
        "--engram-uni-lr-mult",
        type=float,
        default=None,
        help="Optional LR multiplier for engram_table.engram_uni.weight (default: None -> "
             "0.0 when --engram-lr-mult==0.0, min(1.0, engram_lr_mult) when 0<mult<1, else 1.0)",
    )
    p.add_argument(
        "--sft-update-engram-ema",
        action="store_true",
        default=False,
        help="Opt-in: allow EngramTableV4 running-EMA zero-mean updates during SFT "
             "(default: False, frozen via set_ema_update_active(False); snapshots/restores on skips)",
    )
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument(
        "--engram-dropout",
        type=float,
        default=None,
        help="Engram dropout override for SFT (default: None preserves the checkpoint/"
             "preset cfg engram_dropout, 0.1 for v4; pass 0.0 explicitly to disable)",
    )
    p.add_argument(
        "--embed-lr-mult",
        type=float,
        default=0.15,
        help="LR multiplier for the embedding parameters (tok_emb.weight, emb_proj_in.weight, "
             "emb_proj_out_quad.weight) via optim.py's embed_no_decay group (default 0.15 for SFT; "
             "1.0 keeps them in the backbone groups). RMSNorms, biases and step_cond are NOT affected.",
    )
    p.add_argument(
        "--engram-ple-lr-mult",
        type=float,
        default=0.1,
        help="LR multiplier for the Engram v4 PLE gate sites (engram_post_prelude, engram_core_gate, "
             "engram_pre_coda) via optim.py's engram_ple group (default 0.1 for SFT; 1.0 keeps them in "
             "the backbone groups). Independent of --engram-lr-mult, which freezes the engram_table "
             "hash/uni tables.",
    )
    p.add_argument(
        "--loop-ctrl-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for loop-control params (step_cond.*, delta_gate_*, delta_loop_scale); default 1.0",
    )
    p.add_argument(
        "--engram-sparse-adamw",
        action="store_true",
        help="Use row-sparse AdamW for trainable Engram tables (requires engram_lr_mult > 0)",
    )
    p.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="Online EMA shadow decay on active params (0.0 disables; e.g. 0.999)",
    )
    p.add_argument(
        "--ema-eval",
        action="store_true",
        help="Swap the maintained EMA shadow into model weights for final checkpoint/eval export "
             "(requires --ema-decay > 0; default: save ema_state_dict alongside live weights only)",
    )
    p.add_argument(
        "--l2-sp-lambda",
        type=float,
        default=0.0,
        help="L2-SP param-space anchor coefficient toward --anchor-ckpt (0.0 disables)",
    )
    p.add_argument(
        "--anchor-ckpt",
        type=str,
        default="",
        help="L2-SP anchor checkpoint (default: --ckpt when set)",
    )
    p.add_argument(
        "--kl-anchor-ckpt",
        type=str,
        default="",
        help="Frozen reference checkpoint for functional top-k KL anchor",
    )
    p.add_argument("--kl-anchor-weight", type=float, default=0.0)
    p.add_argument("--kl-anchor-every", type=int, default=1)
    p.add_argument(
        "--kl-anchor-mode",
        type=str,
        default="forward",
        choices=["forward", "reverse", "jsd"],
    )
    p.add_argument("--kl-anchor-top-k", type=int, default=32)
    p.add_argument(
        "--kl-anchor-exclude-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude ChatML/stop special token targets (<|im_end|>, <|im_start|>, "
             "<|endoftext|>) from the KL-anchor loss mask so anchoring never fights "
             "stop-token termination (default: True; use --no-kl-anchor-exclude-special-tokens "
             "to opt out)",
    )
    p.add_argument(
        "--pref-mode",
        type=str,
        default="none",
        choices=["none", "dpo", "simpo", "orpo"],
        help="Offline preference training mode reading pairs from --sft-data",
    )
    p.add_argument(
        "--pref-beta",
        type=float,
        default=None,
        help="Preference temperature beta (default depends on --pref-mode: dpo=0.1, simpo=2.0, orpo=1.0)",
    )
    p.add_argument("--pref-gamma", type=float, default=0.5)
    p.add_argument(
        "--pref-sft-weight",
        type=float,
        default=None,
        help="SFT(chosen) term weight for preference modes (default: 1.0 for ORPO, 0.0 else)",
    )
    p.add_argument(
        "--pref-lambda",
        type=float,
        default=0.1,
        help="ORPO preference penalty weight lambda (default 0.1)",
    )
    p.add_argument(
        "--pref-ref-ckpt",
        type=str,
        default="",
        help="Frozen reference checkpoint for DPO (cached per-pair scalar scoring)",
    )
    p.add_argument(
        "--pref-logprob-chunk-size",
        type=int,
        default=128,
        help="Chunk size for memory-safe preference logprob backward (default: 128)",
    )
    p.add_argument(
        "--pref-ref-cache-size",
        type=int,
        default=4096,
        help="Maximum cached DPO reference pair logprobs (default: 4096; <=0 disables caching)",
    )
    p.add_argument(
        "--aux-exit-every",
        type=int,
        default=1,
        help="Stochastic aux-exit cadence in micro-steps (default 1; legacy 4)",
    )
    p.add_argument(
        "--aux-exit-weight",
        type=float,
        default=0.1,
        help="Auxiliary-exit loss weight in stochastic deep supervision (default 0.1)",
    )
    p.add_argument(
        "--aux-self-distill-weight",
        type=float,
        default=0.0,
        help="Stop-grad KL from final exit to early exits (0.0 disables)",
    )
    p.add_argument(
        "--loop-margin-rank-weight",
        type=float,
        default=0.0,
        help="Weight on detached monotonic margin-rank depth ordering loss "
             "relu(m + ce_R - stop_grad(ce_r)) (default: 0.0 disables)",
    )
    p.add_argument(
        "--loop-margin-rank-margin",
        type=float,
        default=0.05,
        help="Margin m (nats) for the SFT margin-rank depth ordering loss (default: 0.05)",
    )
    p.add_argument(
        "--loop-micro-r-cycling",
        "--micro-r-cycling",
        "--micro-r-cycle",
        "--per-micro-r-cycling",
        "--cycle-r-per-micro",
        "--loop-r-cycle",
        dest="loop_micro_r_cycling",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Cycle loop count R across microbatches within one optimizer step instead of one "
             "sampled R per step (default: False; e.g. 4,5,6,7,8,4,...)",
    )
    p.add_argument(
        "--loopcd-mode",
        type=str,
        default="none",
        choices=["none", "logits", "hidden", "hidden_ortho"],
    )
    p.add_argument("--loopcd-alpha", type=float, default=0.0)
    p.add_argument(
        "--loopcd-stop-grad-early",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Detach the LoopCD early exit when computing the guided objective so training "
             "never teaches the early exit to be wrong (default: True)",
    )
    p.add_argument(
        "--loopcd-early-loop",
        type=str,
        default="1",
        help="1-based LoopCD early loop index or 'mid' (R // 2 0-based)",
    )
    p.add_argument(
        "--use-eot-doc-mask",
        action="store_true",
        default=False,
        help="Enable opt-in EOT block-diagonal document attention (wire with --pack)",
    )
    p.add_argument(
        "--doc-boundary-token-ids",
        type=str,
        default="",
        help="Explicit comma-separated doc-boundary token IDs for --use-eot-doc-mask",
    )
    p.add_argument(
        "--strict-torch-load",
        action="store_true",
        default=False,
        help="Fail closed when weights_only=True torch.load fails (no pickle fallback)",
    )
    p.add_argument(
        "--append-replay-eos",
        action="store_true",
        default=False,
        help="Append and supervise an EOS stop token on raw/MC replay rows",
    )
    p.add_argument(
        "--conformal-decay-floor",
        type=float,
        default=None,
        help="Override cfg.conformal_decay_floor (e.g. 0.05) for v4 conformal_g2 models",
    )
    p.add_argument(
        "--engram-pre-coda-loop-decay",
        type=float,
        default=None,
        help="Override cfg.engram_pre_coda_loop_decay (e.g. 0.0)",
    )
    p.add_argument(
        "--engram-loop-depth-decay",
        type=float,
        default=None,
        help="Override cfg.engram_loop_depth_decay (core/PLE loop-depth decay; default inherits)",
    )
    p.add_argument(
        "--use-fused-conformal-g2",
        action="store_true",
        default=False,
        help="Opt-in ConformalG2 pointwise blend/rot Triton fusion (default off; parity-safe)",
    )
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--check-finite-grads",
        action="store_true",
        help="Deprecated no-op flag: grad_norm finiteness is now always checked on every optimizer step",
    )
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--decay-frac", type=float, default=0.20)
    p.add_argument("--ce-chunk-size", type=int, default=1024)

    # Runtime
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--no-compile", action="store_true")
    p.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
    )
    p.add_argument("--compile-optimizer", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument(
        "--grad-checkpoint-mode",
        type=str,
        default=None,
        choices=["none", "mlp", "every2", "full", "loop", "powlu", "tail_loop"],
    )
    p.add_argument(
        "--ckpt-trigger-r",
        type=int,
        default=4,
        help="Minimum loop count R at which tail_loop grad checkpointing activates (default: 4)",
    )
    p.add_argument(
        "--ckpt-from-loop",
        type=int,
        default=3,
        help="0-based loop index from which tail_loop checkpoints core loops (default: 3; "
             "B-6 LC-MoA guard enforces <=3, fallback 2)",
    )
    p.add_argument(
        "--no-prebucket-warmup",
        action="store_true",
        default=False,
        help="Disable pre-bucket torch.compile warmup before step 1",
    )
    p.add_argument(
        "--ce-backend",
        type=str,
        default="auto",
        choices=["auto", "triton", "cce", "cce_torch_compile", "chunked", "liger"],
    )
    p.add_argument(
        "--sdpa-backend",
        type=str,
        default="auto",
        choices=["auto", "cudnn", "flash", "efficient", "math"],
    )
    p.add_argument(
        "--no-fused-ops",
        action="store_true",
        help="Disable custom fused Triton kernels (add+RMSNorm, QK-Norm+RoPE, SwiGLU)",
    )
    p.add_argument("--fp8", action="store_true")
    p.add_argument(
        "--no-fp8",
        dest="fp8",
        action="store_false",
        help="Disable FP8 training (overrides --fp8)",
    )
    p.add_argument(
        "--fp8-recipe",
        type=str,
        default="auto",
        choices=["auto", "tensorwise", "rowwise"],
        help="FP8 recipe: 'auto' resolves via fp8_utils.recommend_fp8_recipe "
        "(rowwise for looped R>1 models, tensorwise otherwise).",
    )
    p.add_argument(
        "--fp8-backend",
        type=str,
        default="torchao",
        choices=["torchao", "native", "mxfp8"],
        help="FP8 linear backend when --fp8 is enabled (P0-2): torchao (default), "
        "native (cached-W fused Triton quant + refresh_fp8_weights post-step), "
        "mxfp8 (1x32 e8m0 via tl.dot_scaled).",
    )
    p.add_argument(
        "--fp8-dw-mode",
        type=str,
        default="bf16",
        choices=["bf16", "fp8_sr", "fp8_rne", "fp8"],
        help="dW mode for native/mxfp8 backends: bf16 (default, Stage A), fp8_sr "
        "(Stage B, stochastic rounding), fp8_rne (Stage B, round-to-nearest), "
        "or the legacy alias fp8 (resolved to fp8_sr).",
    )
    p.add_argument(
        "--fp8-ce",
        action="store_true",
        default=False,
        help="Enable FP8 tensor-core Triton CE path (e4m3 fwd, e5m2 bwd). "
        "WARNING: e5m2 backward grad quantization caused val_loss/gn sawtooth "
        "instability on RTX 5090 (#347). Default is OFF.",
    )
    p.add_argument(
        "--no-fp8-ce",
        action="store_true",
        help="Force-disable FP8 CE path even if the loaded checkpoint config has fp8_ce=True.",
    )
    p.add_argument(
        "--allow-fp8-ce-with-muon",
        action="store_true",
        default=False,
        help=(
            "Explicitly allow --fp8-ce on Muon runs. Default: fp8-ce is force-disabled "
            "on Muon runs because its FP8 e4m3 backward grad quantization caused the "
            "val_loss/grad-norm sawtooth instability on RTX 5090 (#347)."
        ),
    )
    p.add_argument(
        "--deep-supervision",
        type=str,
        default=None,
        choices=["full", "stochastic", "final_only"],
    )
    p.add_argument(
        "--min-loops",
        type=int,
        default=0,
        help="Minimum loop count for variable-loop SFT (0 = fixed model default_num_loops)",
    )
    p.add_argument(
        "--max-loops",
        type=int,
        default=0,
        help="Maximum loop count for variable-loop SFT (0 = fixed model default_num_loops)",
    )
    p.add_argument(
        "--loop-schedule",
        type=str,
        default=None,
        choices=["uniform", "high_weighted", "curriculum"],
        help="How to sample loop count R in [min_loops, max_loops] per step (default: uniform)",
    )
    p.add_argument(
        "--assistant-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Supervise assistant tokens only (default: True)",
    )
    p.add_argument(
        "--pack",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Pack multiple conversations into each fixed-length block (default: False, "
            "i.e. --no-pack: one padded block per conversation). WARNING: model.py applies "
            "full causal attention across the whole block with no document masking, so "
            "--pack lets tokens of one document attend to previous documents in the same "
            "block (cross-document contamination). Only enable when that is acceptable."
        ),
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument(
        "--keep-last-ckpts",
        type=int,
        default=3,
        help="Maximum number of ckpt_step_*.pt files to retain (<=0 keeps all)",
    )
    p.add_argument(
        "--keep-decay-ckpts",
        action="store_true",
        help="Preserve checkpoints saved during WSD decay phase (for WiSE-FT / model souping)",
    )
    p.add_argument("--resume", type=str, default="")
    p.add_argument(
        "--stage-tag",
        type=str,
        default="",
        help=(
            "Free-form stage label (e.g. 'stage3a', 'stage3b') recorded in checkpoint "
            "extra_meta['stage'] so the 3a -> 3b handoff is auditable."
        ),
    )
    p.add_argument("--backup-dir", type=str, default="")
    p.add_argument("--backup-url", type=str, default="")
    p.add_argument("--small-engram-for-test", action="store_true")
    p.add_argument(
        "--chat-smoke-eval",
        action="store_true",
        help="Run eval_chat_smoke.py after SFT finishes and dump chat_smoke.md/json in out-dir",
    )
    args = p.parse_args(argv)
    if args.preset == "math-100m":
        if args.max_tokens is None:
            args.max_tokens = 100_000_000
        if args.lr is None:
            args.lr = 2e-5
        if args.lr_schedule is None:
            args.lr_schedule = "wsd"
        if args.grad_checkpoint_mode is None:
            args.grad_checkpoint_mode = "loop"
        if args.deep_supervision is None:
            args.deep_supervision = "stochastic"
        if args.loop_schedule is None:
            args.loop_schedule = "curriculum"
        if args.min_loops == 0 and args.max_loops == 0:
            args.min_loops = 4
            args.max_loops = 8
    elif args.preset == "chat-40m":
        if args.max_tokens is None:
            args.max_tokens = 40_000_000
        if args.lr is None:
            args.lr = 1.5e-5
        if args.lr_schedule is None:
            args.lr_schedule = "wsd"
        if args.grad_checkpoint_mode is None:
            args.grad_checkpoint_mode = "loop"
        if args.deep_supervision is None:
            args.deep_supervision = "stochastic"
        if args.loop_schedule is None:
            args.loop_schedule = "uniform"
        if args.min_loops == 0 and args.max_loops == 0:
            args.min_loops = 4
            args.max_loops = 8
    elif args.preset == "stage3a":
        # Stage 3a General Instruct: moderate budget, gentle LR, uniform loops.
        if args.max_tokens is None:
            args.max_tokens = 60_000_000
        if args.lr is None:
            args.lr = 1.5e-5
        if args.lr_schedule is None:
            args.lr_schedule = "wsd"
        if args.grad_checkpoint_mode is None:
            args.grad_checkpoint_mode = "loop"
        if args.deep_supervision is None:
            args.deep_supervision = "stochastic"
        if args.loop_schedule is None:
            args.loop_schedule = "uniform"
        if args.min_loops == 0 and args.max_loops == 0:
            args.min_loops = 4
            args.max_loops = 8
        if not args.stage_tag:
            args.stage_tag = "stage3a"
    elif args.preset == "stage3b":
        # Stage 3b Distilled Reasoning: starts from the Stage 3a checkpoint via --ckpt
        # (fresh optimizer + fresh LR schedule), lower LR, loop schedule biased to deep R.
        if args.max_tokens is None:
            args.max_tokens = 80_000_000
        if args.lr is None:
            args.lr = 1e-5
        if args.lr_schedule is None:
            args.lr_schedule = "wsd"
        if args.grad_checkpoint_mode is None:
            args.grad_checkpoint_mode = "loop"
        if args.deep_supervision is None:
            args.deep_supervision = "stochastic"
        if args.loop_schedule is None:
            args.loop_schedule = "high_weighted"
        if args.min_loops == 0 and args.max_loops == 0:
            args.min_loops = 4
            args.max_loops = 8
        if not args.stage_tag:
            args.stage_tag = "stage3b"
    else:
        if args.max_tokens is None:
            args.max_tokens = 200_000_000
        if args.lr is None:
            args.lr = 2e-5
        if args.lr_schedule is None:
            args.lr_schedule = "cosine"
        if args.grad_checkpoint_mode is None:
            args.grad_checkpoint_mode = "none"
        if args.deep_supervision is None:
            args.deep_supervision = "full"
        if args.loop_schedule is None:
            args.loop_schedule = "uniform"
    if not (0.0 <= args.min_lr_ratio <= 1.0):
        p.error(f"--min-lr-ratio must be within [0.0, 1.0]; got {args.min_lr_ratio}")
    # P2-4: validate warmup/decay fractions (must not overlap or be out of range).
    if not (0.0 <= args.warmup_frac <= 1.0):
        p.error(f"--warmup-frac must be within [0.0, 1.0]; got {args.warmup_frac}")
    if not (0.0 <= args.decay_frac <= 1.0):
        p.error(f"--decay-frac must be within [0.0, 1.0]; got {args.decay_frac}")
    if args.warmup_frac + args.decay_frac > 1.0 + 1e-9:
        p.error(
            f"--warmup-frac + --decay-frac must be <= 1.0; got "
            f"{args.warmup_frac} + {args.decay_frac}"
        )
    if args.pref_beta is None:
        args.pref_beta = _default_pref_beta(args.pref_mode)
    if not (0.0 < float(args.pref_beta)):
        p.error("--pref-beta must be positive")
    if float(args.pref_gamma) < 0.0:
        p.error("--pref-gamma must be >= 0")
    if not (0.0 <= float(args.ema_decay) < 1.0):
        p.error(f"--ema-decay must be in [0, 1); got {args.ema_decay}")
    if bool(getattr(args, "ema_eval", False)) and float(args.ema_decay) <= 0.0:
        warnings.warn(
            "--ema-eval requires --ema-decay > 0; no EMA shadow is constructed, "
            "so EMA export/eval is skipped.",
            UserWarning,
            stacklevel=2,
        )
    if float(args.l2_sp_lambda) < 0.0:
        p.error("--l2-sp-lambda must be >= 0")
    if float(args.kl_anchor_weight) < 0.0:
        p.error("--kl-anchor-weight must be >= 0")
    if int(args.kl_anchor_every) < 1:
        p.error("--kl-anchor-every must be >= 1")
    if int(args.kl_anchor_top_k) < 1:
        p.error("--kl-anchor-top-k must be >= 1")
    if int(args.aux_exit_every) < 1:
        p.error("--aux-exit-every must be >= 1")
    if float(args.aux_exit_weight) < 0.0:
        p.error("--aux-exit-weight must be >= 0")
    if float(args.aux_self_distill_weight) < 0.0:
        p.error("--aux-self-distill-weight must be >= 0")
    if float(args.loop_margin_rank_weight) < 0.0:
        p.error("--loop-margin-rank-weight must be >= 0")
    if float(args.loop_margin_rank_margin) < 0.0:
        p.error("--loop-margin-rank-margin must be >= 0")
    if int(getattr(args, "pref_logprob_chunk_size", 128)) < 1:
        p.error("--pref-logprob-chunk-size must be >= 1")
    eldd = getattr(args, "engram_loop_depth_decay", None)
    if eldd is not None:
        eldd_v = float(eldd)
        if not math.isfinite(eldd_v) or eldd_v < 0.0:
            p.error(
                f"--engram-loop-depth-decay must be finite and >= 0; got {eldd}"
            )
    if float(args.loopcd_alpha) < 0.0:
        p.error("--loopcd-alpha must be >= 0")
    if int(getattr(args, "ckpt_trigger_r", 4)) < 1:
        p.error("--ckpt-trigger-r must be >= 1")
    if int(getattr(args, "ckpt_from_loop", 3)) < 0:
        p.error("--ckpt-from-loop must be >= 0")
    eulm = getattr(args, "engram_uni_lr_mult", None)
    if eulm is not None:
        eulm_v = float(eulm)
        if not math.isfinite(eulm_v) or eulm_v < 0.0:
            p.error(f"--engram-uni-lr-mult must be finite and >= 0; got {eulm}")
    if str(args.loopcd_early_loop) != "mid":
        try:
            int(args.loopcd_early_loop)
        except ValueError:
            p.error("--loopcd-early-loop must be an int or 'mid'")
    if float(args.kl_anchor_weight) > 0.0 and not args.kl_anchor_ckpt:
        p.error("--kl-anchor-weight > 0 requires --kl-anchor-ckpt")
    if (
        float(args.kl_anchor_weight) > 0.0
        and str(args.loopcd_mode) != "none"
        and float(args.loopcd_alpha) > 0.0
    ):
        p.error(
            "--kl-anchor-weight cannot be combined with active --loopcd-* "
            "(the anchor does not consume LoopCD-guided logits)"
        )
    if float(args.l2_sp_lambda) > 0.0 and not (args.anchor_ckpt or args.ckpt):
        # A resume may supply the anchor snapshot path only via --anchor-ckpt
        # (because --ckpt conflicts with --resume); catch missing anchors early.
        if not args.resume:
            p.error("--l2-sp-lambda > 0 requires --anchor-ckpt or --ckpt")
    if args.pref_sft_weight is None:
        args.pref_sft_weight = 1.0 if args.pref_mode == "orpo" else 0.0
    if float(args.pref_sft_weight) < 0.0:
        p.error("--pref-sft-weight must be >= 0")
    if args.pref_mode != "none" and not args.sft_data:
        p.error("--pref-mode requires --sft-data pointing at a preference JSONL")
    if args.pref_mode != "none":
        if bool(getattr(args, "pack", False)):
            p.error(
                "--pref-mode cannot be combined with --pack (preference mode scores "
                "per-pair sequences; packing is unsupported)"
            )
        if float(args.kl_anchor_weight) > 0.0:
            p.error("--kl-anchor-weight is ignored/unsupported with --pref-mode")
        if str(args.loopcd_mode) != "none" or float(args.loopcd_alpha) > 0.0:
            p.error("--loopcd-* is ignored/unsupported with --pref-mode")
        if args.pref_mode == "dpo" and args.resume and not args.pref_ref_ckpt:
            p.error(
                "--pref-mode dpo --resume requires an explicit --pref-ref-ckpt "
                "(the reference must not silently reset to the resumed policy)"
            )
    return args


def _default_pref_beta(pref_mode: str) -> float:
    """Per-mode default preference beta: DPO 0.1, SimPO 2.0, ORPO 1.0."""
    mode = str(pref_mode or "none")
    if mode == "simpo":
        return 2.0
    if mode == "orpo":
        return 1.0
    return 0.1


def _cycle_micro_loops(loop_min: int, loop_max: int, global_micro: int) -> int:
    """Deterministically cycle R across microbatches within/between optimizer steps."""
    lo = int(loop_min)
    hi = max(lo, int(loop_max))
    n = hi - lo + 1
    return lo + (int(global_micro) % n)


def _adjacent_aux_exit_index(cfg, num_loops: int) -> int:
    """Previous depth (R-2 loops) aux exit for adjacent margin-rank ordering."""
    if int(num_loops) <= 1:
        return -1
    r_min_sup = max(0, int(getattr(cfg, "r_min_sup", 0)))
    hi = int(num_loops) - 2
    if hi < r_min_sup:
        return -1
    return max(r_min_sup, min(hi, int(num_loops) - 3))


def _sample_step_loops(
    loop_min: int,
    loop_max: int,
    step: int,
    total_steps: int,
    schedule: str = "uniform",
) -> int:
    """Sample loop count R in [loop_min, loop_max] for a training step."""
    if loop_max <= loop_min:
        return int(loop_min)
    choices = list(range(loop_min, loop_max + 1))
    if schedule == "high_weighted":
        # Weight higher loop counts proportionally to R so deeper reasoning loops get more updates.
        return random.choices(choices, weights=[float(r) for r in choices], k=1)[0]
    if schedule == "curriculum":
        frac = min(1.0, max(0.0, float(step - 1) / float(max(1, total_steps - 1))))
        if frac < 0.5:
            # First half: linearly unlock from loop_min up to loop_max.
            hi = loop_min + int(round((loop_max - loop_min) * (frac * 2.0)))
            hi = max(loop_min, min(loop_max, hi))
            return random.randint(loop_min, hi)
        # Second half: bias toward upper half of [loop_min, loop_max] while retaining lower loops.
        mid = (loop_min + loop_max) // 2
        weights = [1.0 if r < mid else 2.5 for r in choices]
        return random.choices(choices, weights=weights, k=1)[0]
    return random.randint(loop_min, loop_max)


def _strip_wrapper_prefixes(sd: dict[str, Any]) -> dict[str, Any]:
    """Strip torch.compile (`_orig_mod.`) and DDP (`module.`) key prefixes.

    Checkpoints saved from compiled/wrapped models carry prefixed state-dict keys
    that fail a strict load into the unwrapped model. Strips repeatedly (nested
    wrappers) and refuses key collisions after stripping.
    """
    prefixes = ("_orig_mod.", "module.")
    out: dict[str, Any] = {}
    for k, v in sd.items():
        nk = k
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if nk.startswith(p):
                    nk = nk[len(p):]
                    changed = True
        if nk in out:
            raise ValueError(
                f"key collision after stripping wrapper prefixes: {k!r} -> {nk!r}"
            )
        out[nk] = v
    return out


def _safe_torch_load(
    path: Path | str, map_location: Any = "cpu", *, strict: bool = False
) -> Any:
    """Load a checkpoint safely; `strict=True` fails closed on weights_only errors.

    P1-32: without `--strict-torch-load` the legacy fallback to
    `weights_only=False` remains (with a loud warning) for old checkpoints; with
    the flag any UnpicklingError / RuntimeError propagates instead of executing a
    pickle payload or masking corruption.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if strict:
            raise
        warnings.warn(
            f"weights_only=True torch.load failed for {path} ({exc}); "
            "falling back to weights_only=False for legacy checkpoint compatibility.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.load(path, map_location=map_location, weights_only=False)


def _resolve_fp8_ce(cfg: Any, args: Any) -> None:
    """Resolve the fp8_ce flag for KD/SFT/GRPO training scripts.

    Unlike train.py (which defaults to inheriting fp8_ce from checkpoint metadata),
    KD/SFT/GRPO default to fp8_ce=False because the e5m2 backward grad quantization
    caused val_loss/gn sawtooth instability on RTX 5090 (#347). The flag must be
    explicitly opted into via --fp8-ce. --no-fp8-ce force-disables it even when
    the loaded checkpoint config has fp8_ce=True.

    P1-4 (r2): delegates to the centralized `optim.resolve_fp8_ce_flag` so SFT
    applies the same muon guard, backend/eligibility check and quad-RBF
    effectiveness requirement as pretrain/KD/GRPO (previously SFT set
    cfg.fp8_ce=True with no guards and persisted it while the default
    non-quad variant never consumed it).
    """
    resolve_fp8_ce_flag(
        cfg,
        args,
        stage="sft",
        inherit_checkpoint=False,
        quad_rbf_effective=bool(getattr(cfg, "use_quad_rbf_head", False)),
    )


def _should_specialize_compile_float(torch_version: Optional[str] = None) -> bool:
    """Whether to enable Dynamo float specialization under torch.compile.

    PyTorch <= 2.14 needs specialize_float=True to avoid the cross-HOP symfloat
    freevar lift failure (pytorch#193194). PyTorch >= 2.15 includes the upstream
    fix and fails AOTAutograd with
    "as_strided(): argument 'storage_offset' must be int, not SymFloat" when
    specialize_float is forced True (observed on 2.16.0+cu132 at R=5, #1030).
    Unknown/unparseable versions keep the safer runtime default (False).
    """
    raw = str(
        torch_version if torch_version is not None else getattr(torch, "__version__", "")
    )
    base = raw.strip().split("+", 1)[0]
    parts = base.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1])
    except (IndexError, ValueError):
        return False
    return (major, minor) <= (2, 14)


def _compile_sft_model(model: torch.nn.Module, args: argparse.Namespace):
    """Compile the SFT model, disabling inductor CUDA graphs for dynamic --no-pack T."""
    compile_mode, dynamic = _resolve_sft_compile_config(args)
    # Under dynamic=True, PyTorch <= 2.14 wraps plain Python float sources (e.g.
    # RMSNorm.eps, dropout p, loop_depth_decay) as symfloat proxies. If the first
    # read happens inside a non-reentrant checkpoint HOP body, the cached `.item()`
    # proxy belongs to that subgraph; the next per-R sibling checkpoint then fails
    # lifting it through the parent chain to root with
    # "AssertionError: lift_tracked_freevar_to_input should not be called on root
    # SubgraphTracer" (pytorch#193194, fixed in pytorch#193254). These config
    # scalars are static, so specialize them on affected versions; tensor shape
    # dynamism stays enabled and the loop checkpoint traces with zero graph breaks.
    #
    # torch >= 2.15 (e.g. Modal's 2.16.0+cu132) has the upstream checkpoint fix
    # and forcing specialize_float=True instead breaks AOTAutograd on the next
    # dynamic loop graph (R=5): "TypeError: as_strided(): argument
    # 'storage_offset' (position 3) must be int, not SymFloat" in meta_select.
    # Leave the runtime default (False) on those versions.
    torch._dynamo.config.specialize_float = _should_specialize_compile_float()
    return torch.compile(model, mode=compile_mode, dynamic=dynamic)


def _is_oom_error(err: BaseException) -> bool:
    oom_types = (torch.OutOfMemoryError,)
    if isinstance(err, oom_types):
        return True
    inner = getattr(err, "inner_exception", None)
    if inner is not None and isinstance(inner, oom_types):
        return True
    cause = getattr(err, "__cause__", None)
    if cause is not None and isinstance(cause, oom_types):
        return True
    return False


def _run_sft_prebucket_warmup(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    *,
    device: torch.device,
    autocast_ctx,
    seq_len: int,
    batch_size: int,
    loop_min: int,
    loop_max: int,
    deep_supervision: str,
    aux_exit_tensors: list[torch.Tensor],
    aux_exit_weight: float,
    aux_self_distill_weight: float,
    loopcd_mode: str,
    loopcd_alpha: float,
    loopcd_early_arg: int | str,
    loopcd_stop_grad_early: bool,
    loop_margin_rank_weight: float,
    loop_margin_rank_margin: float,
    return_final_hidden: bool,
    doc_boundary_kw: Optional[tuple[int, ...]],
    sft_keep_grads: bool,
    use_inductor_cudagraphs: bool,
    kl_anchor_ref: Optional[torch.nn.Module] = None,
    kl_ref_compute_dtype: Optional[torch.dtype] = None,
) -> int:
    """Pre-warm compiled SFT (R, aux_exit) buckets with Wave 4 B-3 EMA snapshot/restore.

    Never toggles _ema_update_active (which would invalidate Dynamo guards and break
    engram_table=None). Re-raises OOM errors (#18.5).
    """
    py_rng = random.getstate()
    torch_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    ema_snap = _snapshot_engram_ema_buffers(model)
    t_warm0 = time.perf_counter()
    n_warm = 0
    try:
        r_list: list[Optional[int]] = (
            list(range(int(loop_min), int(loop_max) + 1))
            if bool(getattr(cfg, "is_looped", False))
            else [None]
        )
        r_min_sup_w = max(0, int(getattr(cfg, "r_min_sup", 0)))
        for b_r in r_list:
            if b_r is not None and deep_supervision == "stochastic":
                # 0-D tensor aux_exit shares one compiled graph across all >=0 indices.
                aux_specs: list[tuple[int | torch.Tensor, float]] = [(-1, 0.0)]
                if int(b_r) - 1 - r_min_sup_w > 0 and r_min_sup_w < len(aux_exit_tensors):
                    aux_specs.append((aux_exit_tensors[r_min_sup_w], aux_self_distill_weight))
            else:
                sd_w_w = aux_self_distill_weight if deep_supervision == "full" else 0.0
                aux_specs = [(-1, sd_w_w)]
            for aux_arg, sd_w_w in aux_specs:
                x_w = torch.randint(0, int(cfg.vocab_size), (int(batch_size), int(seq_len)), device=device)
                y_w = torch.randint(0, int(cfg.vocab_size), (int(batch_size), int(seq_len)), device=device)
                optimizer.zero_grad(set_to_none=not sft_keep_grads)
                if use_inductor_cudagraphs:
                    torch.compiler.cudagraph_mark_step_begin()
                with autocast_ctx():
                    if b_r is not None:
                        fwd_kw: dict[str, Any] = dict(
                            targets=y_w,
                            num_loops=int(b_r),
                            deep_supervision=deep_supervision,
                            aux_exit=aux_arg,
                            aux_exit_weight=aux_exit_weight,
                            aux_self_distill_weight=sd_w_w,
                            loopcd_mode=loopcd_mode,
                            loopcd_alpha=loopcd_alpha,
                            loopcd_early_loop=loopcd_early_arg,
                            loopcd_stop_grad_early=loopcd_stop_grad_early,
                        )
                        if loop_margin_rank_weight > 0.0:
                            fwd_kw["margin_rank_weight"] = loop_margin_rank_weight
                            fwd_kw["margin_rank_margin"] = loop_margin_rank_margin
                    else:
                        fwd_kw = dict(targets=y_w)
                    if return_final_hidden:
                        fwd_kw["return_final_hidden"] = True
                    if doc_boundary_kw is not None:
                        fwd_kw["doc_boundary_token_ids"] = doc_boundary_kw
                    out_w = model(x_w, **fwd_kw)
                out_w.loss.backward()
                n_warm += 1
            if kl_anchor_ref is not None:
                x_ref_w = torch.randint(
                    0, int(cfg.vocab_size), (int(batch_size), int(seq_len)), device=device
                )
                raw_ref = unwrap_model(kl_anchor_ref)
                ref_params = inspect.signature(raw_ref.forward).parameters
                ref_kw: dict[str, Any] = {"return_logits": False, "return_final_hidden": True}
                if b_r is not None and "num_loops" in ref_params:
                    ref_kw["num_loops"] = int(b_r)
                if doc_boundary_kw is not None and "doc_boundary_token_ids" in ref_params:
                    ref_kw["doc_boundary_token_ids"] = doc_boundary_kw
                ref_amp_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=kl_ref_compute_dtype)
                    if (
                        device.type == "cuda"
                        and kl_ref_compute_dtype in (torch.bfloat16, torch.float16)
                    )
                    else nullcontext()
                )
                with torch.no_grad(), ref_amp_ctx:
                    kl_anchor_ref(x_ref_w, **ref_kw)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        print(
            f"[sft-prebucket-warmup] warmed {n_warm} (R, aux) buckets in "
            f"{time.perf_counter() - t_warm0:.1f}s",
            flush=True,
        )
    except Exception as err:
        if _is_oom_error(err):
            raise
        print(f"[sft-prebucket-warmup] warning: skipped ({err})", flush=True)
    finally:
        optimizer.zero_grad(set_to_none=not sft_keep_grads)
        _restore_engram_ema_buffers(model, ema_snap)
        random.setstate(py_rng)
        torch.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    return n_warm


def train_sft(
    args: argparse.Namespace,
    tokenizer=None,
    model_overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    set_seed(args.seed)
    pref_mode_early = str(getattr(args, "pref_mode", "none") or "none")
    if pref_mode_early != "none":
        if bool(getattr(args, "pack", False)):
            raise ValueError("--pref-mode cannot be combined with --pack")
        if float(getattr(args, "kl_anchor_weight", 0.0)) > 0.0:
            raise ValueError("--kl-anchor-weight is unsupported with --pref-mode")
        if (
            str(getattr(args, "loopcd_mode", "none") or "none") != "none"
            or float(getattr(args, "loopcd_alpha", 0.0)) > 0.0
        ):
            raise ValueError("--loopcd-* is unsupported with --pref-mode")
        if pref_mode_early == "dpo" and bool(getattr(args, "resume", "")) and not str(
            getattr(args, "pref_ref_ckpt", "") or ""
        ):
            raise ValueError(
                "--pref-mode dpo --resume requires an explicit --pref-ref-ckpt"
            )
    if getattr(args, "pref_beta", None) is None:
        args.pref_beta = _default_pref_beta(pref_mode_early)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if use_cuda and args.dtype == "bf16":
        amp_dtype = torch.bfloat16
    elif use_cuda and args.dtype == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.float32

    use_amp = use_cuda and amp_dtype in (torch.bfloat16, torch.float16)
    autocast_ctx = (
        (lambda: torch.amp.autocast(device_type="cuda", dtype=amp_dtype))
        if use_amp
        else nullcontext
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strict_load = bool(getattr(args, "strict_torch_load", False))
    resume_path = find_resume_checkpoint(out_dir, args.resume)
    if resume_path is not None and args.ckpt:
        # Stage-handoff hazard: --ckpt means "start a NEW stage from these weights with a
        # fresh optimizer/LR schedule", but a resume payload would silently override that
        # and continue the old stage's optimizer state and step counter. Refuse loudly.
        raise ValueError(
            f"--ckpt {args.ckpt} conflicts with --resume {args.resume!r} resolving to "
            f"{resume_path}. For a stage handoff (e.g. Stage 3a -> 3b) pass --ckpt with a "
            "FRESH --out-dir (or --resume ''), so the optimizer and LR schedule restart cleanly."
        )
    resume_payload = (
        _safe_torch_load(resume_path, map_location="cpu", strict=strict_load)
        if resume_path is not None
        else None
    )
    if resume_payload is not None:
        # P0-13 / Wave 4 #18.6: fail closed on weights-only checkpoints or missing
        # optimizer state instead of silently falling back to a cold optimizer.
        if bool(resume_payload.get("weights_only_checkpoint", False)):
            raise ValueError(
                f"Cannot --resume from weights-only checkpoint {resume_path} "
                "(weights_only_checkpoint=True); pass --ckpt with a fresh --out-dir "
                "to start a new training stage from these weights."
            )
        if not isinstance(resume_payload.get("optimizer_state_dict"), dict):
            raise ValueError(
                f"Cannot --resume from checkpoint {resume_path}: missing or invalid "
                "'optimizer_state_dict' (expected dict, got "
                f"{type(resume_payload.get('optimizer_state_dict')).__name__}); "
                "refusing to silently fall back to a cold optimizer."
            )

    engram_dropout_arg = getattr(args, "engram_dropout", None)

    def _apply_cfg_overrides(cfg_obj: ModelConfig) -> None:
        if engram_dropout_arg is not None:
            ed = float(engram_dropout_arg)
            if not (0.0 <= ed <= 1.0):
                raise ValueError(f"--engram-dropout must be in [0, 1], got {ed}")
            cfg_obj.engram_dropout = ed
        cdf = getattr(args, "conformal_decay_floor", None)
        if cdf is not None:
            cdf_v = float(cdf)
            if not math.isfinite(cdf_v) or not (0.0 <= cdf_v <= 1.0):
                raise ValueError(f"--conformal-decay-floor must be in [0, 1], got {cdf}")
            cfg_obj.conformal_decay_floor = cdf_v
        pcld = getattr(args, "engram_pre_coda_loop_decay", None)
        if pcld is not None:
            pcld_v = float(pcld)
            if not math.isfinite(pcld_v) or pcld_v < 0.0:
                raise ValueError(
                    f"--engram-pre-coda-loop-decay must be finite and >= 0, got {pcld}"
                )
            cfg_obj.engram_pre_coda_loop_decay = pcld_v
        eldd = getattr(args, "engram_loop_depth_decay", None)
        if eldd is not None:
            eldd_v = float(eldd)
            if not math.isfinite(eldd_v) or eldd_v < 0.0:
                raise ValueError(
                    f"--engram-loop-depth-decay must be finite and >= 0, got {eldd}"
                )
            cfg_obj.engram_loop_depth_decay = eldd_v
        if bool(getattr(args, "use_fused_conformal_g2", False)):
            cfg_obj.use_fused_conformal_g2 = True
        if hasattr(args, "loopcd_stop_grad_early"):
            cfg_obj.loopcd_stop_grad_early = bool(
                getattr(args, "loopcd_stop_grad_early", True)
            )
        if bool(getattr(args, "use_eot_doc_mask", False)):
            cfg_obj.use_eot_doc_mask = True
        # P0-15: zero Stage-1 pretraining aux losses by default in SFT so they do
        # not leak into SFT training loss or checkpoints.
        if hasattr(cfg_obj, "dispersion_loss_weight"):
            cfg_obj.dispersion_loss_weight = float(
                getattr(args, "dispersion_loss_weight", 0.0) or 0.0
            )
        if hasattr(cfg_obj, "loop_mtp_weight"):
            cfg_obj.loop_mtp_weight = float(
                getattr(args, "loop_mtp_weight", 0.0) or 0.0
            )

    # Audit trail for iterative rounds (--ckpt handoffs): recorded into every
    # checkpoint this run writes so RFT/RL iterations stay traceable.
    init_from_meta: dict[str, Any] = {}
    ckpt_payload: Optional[dict[str, Any]] = None
    # When --fp8 is on, weight loading is DEFERRED until after apply_fp8_training so
    # Float8Linear modules exist to receive the checkpoint entries (mirrors train.py).
    pending_state_dict: Optional[dict[str, Any]] = None
    if resume_payload is not None:
        cfg = ModelConfig.from_dict(resume_payload["config"])
        cfg.ce_chunk_size = args.ce_chunk_size
        cfg.ce_backend = args.ce_backend
        cfg.sdpa_backend = args.sdpa_backend
        cfg.use_fused_ops = not args.no_fused_ops
        _apply_cfg_overrides(cfg)
        _resolve_fp8_ce(cfg, args)
        model = build_model(cfg, load_canon_from_tokenizer=False)
        if args.fp8:
            pending_state_dict = _strip_optional_unused_aux_keys(
                model, cfg, _strip_wrapper_prefixes(dict(resume_payload["model_state_dict"]))
            )
        else:
            model.load_state_dict(
                _strip_optional_unused_aux_keys(
                    model, cfg, _strip_wrapper_prefixes(dict(resume_payload["model_state_dict"]))
                ),
                strict=True,
            )
        # P1-9/P2-5: preserve provenance recorded when this run was first created.
        saved_init = resume_payload.get("init_from")
        if isinstance(saved_init, dict):
            init_from_meta = dict(saved_init)
    elif args.ckpt:
        ckpt_payload = _safe_torch_load(Path(args.ckpt), map_location="cpu", strict=strict_load)
        cfg = ModelConfig.from_dict(ckpt_payload["config"])
        cfg.ce_chunk_size = args.ce_chunk_size
        cfg.ce_backend = args.ce_backend
        cfg.sdpa_backend = args.sdpa_backend
        cfg.use_fused_ops = not args.no_fused_ops
        _apply_cfg_overrides(cfg)
        _resolve_fp8_ce(cfg, args)
        model = build_model(cfg, load_canon_from_tokenizer=False)
        if args.fp8:
            pending_state_dict = _strip_optional_unused_aux_keys(
                model, cfg, _strip_wrapper_prefixes(dict(ckpt_payload["model_state_dict"]))
            )
        else:
            model.load_state_dict(
                _strip_optional_unused_aux_keys(
                    model, cfg, _strip_wrapper_prefixes(dict(ckpt_payload["model_state_dict"]))
                ),
                strict=True,
            )
        src_stage = ckpt_payload.get("stage", "")
        src_merge = ckpt_payload.get("merge_meta")
        init_from_meta = {
            "ckpt": str(args.ckpt),
            "step": int(ckpt_payload.get("step", 0) or 0),
            "tokens_seen": int(ckpt_payload.get("tokens_seen", 0) or 0),
            "stage": src_stage,
            "merge_mode": (
                src_merge.get("mode") if isinstance(src_merge, dict) else None
            ),
        }
        print(
            f"[sft] loaded weights from {args.ckpt}"
            + (f" (source stage={src_stage})" if src_stage else "")
            + (
                f" (source step={init_from_meta['step']}, "
                f"tokens_seen={init_from_meta['tokens_seen']}, "
                f"merge_mode={init_from_meta['merge_mode']})"
                if init_from_meta["step"] or init_from_meta["merge_mode"]
                else ""
            )
            + " (optimizer state discarded; fresh optimizer + LR schedule for this round)",
            flush=True,
        )
    else:
        ov: dict[str, Any] = {
            "ce_chunk_size": args.ce_chunk_size,
            "ce_backend": args.ce_backend,
            "sdpa_backend": args.sdpa_backend,
            "use_fused_ops": not args.no_fused_ops,
            "use_fused_conformal_g2": bool(
                getattr(args, "use_fused_conformal_g2", False)
            ),
        }
        if engram_dropout_arg is not None:
            ov["engram_dropout"] = float(engram_dropout_arg)
        if args.small_engram_for_test:
            base_preset = get_preset_config(args.variant)
            n2 = len(base_preset.engram_2gram_primes)
            n3 = len(base_preset.engram_3gram_primes)
            ov["engram_2gram_primes"] = (1009, 1013, 1019, 1021, 1031, 1033)[:n2]
            ov["engram_3gram_primes"] = (2003, 2011, 2017, 2027, 2029, 2039)[:n3]
        if model_overrides:
            ov.update(model_overrides)
        cfg = get_preset_config(args.variant, **ov)
        _apply_cfg_overrides(cfg)
        _resolve_fp8_ce(cfg, args)
        model = build_model(cfg, load_canon_from_tokenizer=False)

    sft_update_engram_ema = bool(getattr(args, "sft_update_engram_ema", False))
    if getattr(model, "engram_table", None) is not None:
        model.engram_table.dropout.p = float(cfg.engram_dropout)
        # P1-04: freeze Engram EMA zero-mean updates by default during SFT so pad
        # tokens and skipped steps cannot drift the Stage-1 baseline; opt-in via
        # --sft-update-engram-ema (which snapshots/restores on skipped steps).
        if hasattr(model.engram_table, "set_ema_update_active"):
            model.engram_table.set_ema_update_active(sft_update_engram_ema)
        # P0-15: only activate Forking replay freq-mask when a real corpus frequency
        # table is loaded (never activate the inverted-polarity within-seq fallback).
        if hasattr(model.engram_table, "set_freq_mask_active"):
            tau_f = int(getattr(cfg, "engram_freq_mask_tau", 8))
            has_corpus_freq = getattr(model.engram_table, "_corpus_bucket_freq", None) is not None
            model.engram_table.set_freq_mask_active(bool(has_corpus_freq), tau=tau_f)

    ckpt_mode = args.grad_checkpoint_mode
    if args.grad_checkpoint and ckpt_mode == "none":
        ckpt_mode = "full"

    req_min_loops = args.min_loops
    req_max_loops = args.max_loops
    if (
        resume_payload is not None
        and req_min_loops == 0
        and req_max_loops == 0
        and "loop_range" in resume_payload
    ):
        lr_saved = resume_payload["loop_range"]
        req_min_loops = int(lr_saved.get("min", 0))
        req_max_loops = int(lr_saved.get("max", 0))
    loop_min, loop_max = resolve_loop_range(cfg, req_min_loops, req_max_loops)
    prev_max_trained = (
        (cfg.max_trained_loops if cfg.max_trained_loops > 0 else cfg.default_num_loops)
        if cfg.is_looped
        else 0
    )

    ckpt_mode, eff_ckpt_trigger_r, eff_ckpt_from_loop = _configure_grad_checkpointing(
        model,
        cfg,
        ckpt_mode,
        ckpt_trigger_r=int(getattr(args, "ckpt_trigger_r", 4)),
        ckpt_from_loop=int(getattr(args, "ckpt_from_loop", 3)),
    )
    model.set_sdpa_backend(args.sdpa_backend)
    model.set_fused_ops(not args.no_fused_ops)
    # Resolve the FP8 recipe once the model config is known ('auto' -> rowwise for
    # looped R>1 models, tensorwise otherwise; matches train.py / train_kd.py).
    fp8_recipe = args.fp8_recipe
    if fp8_recipe == "auto":
        fp8_recipe = recommend_fp8_recipe(
            bool(getattr(cfg, "is_looped", False)),
            int(getattr(cfg, "default_num_loops", 1)),
        )
    model.to(device)
    fp8_backend = str(getattr(args, "fp8_backend", "torchao"))
    if args.fp8:
        fp8_stats = apply_fp8_training(model, recipe=fp8_recipe, fp8_backend=fp8_backend, dw_mode=resolve_fp8_dw_mode(getattr(args, "fp8_dw_mode", "bf16")))
        print(
            f"[sft-fp8] backend={fp8_backend} recipe={fp8_recipe} converted={fp8_stats['converted']} "
            f"skipped={fp8_stats['skipped']}",
            flush=True,
        )
    if pending_state_dict is not None:
        # Deferred load (fp8 runs): Float8Linear modules now exist to receive the
        # checkpoint entries, so fp8->fp8 resumes and bf16->fp8 warm starts both load.
        model.load_state_dict(
            _strip_optional_unused_aux_keys(model, cfg, pending_state_dict), strict=True
        )
        pending_state_dict = None
        if args.fp8:
            # P0-2: loading weights invalidates cached FP8/MXFP8 quantizations.
            n_refreshed = refresh_fp8_weights(model)
            if n_refreshed:
                print(f"[sft-fp8] refreshed {n_refreshed} cached weight(s) after load_state_dict", flush=True)
    if cfg.is_looped and loop_max > prev_max_trained:
        # Warm-start newly unlocked loop conditioning slots from the last trained
        # slot. Run AFTER any deferred --fp8 load_state_dict so loading the
        # checkpoint cannot clobber the extended slots.
        _extend_loop_slots_on_model(model, cfg, prev_max_trained, loop_max)
    # FP8 provenance persisted into every checkpoint this run writes (recipe + the
    # resolved fp8_ce flag) so resumes and cooldown transitions stay auditable.
    sft_fp8_meta = {
        "fp8": {
            "enabled": bool(args.fp8),
            "recipe": fp8_recipe,
            "fp8_ce": bool(getattr(cfg, "fp8_ce", False)),
        }
    }
    param_counts = count_parameters(model)

    if tokenizer is None:
        tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)

    # P0-14: decouple engram_uni freezing/LR from engram_hash so --engram-lr-mult 0.0
    # still freezes both tables by default, damped 0.05 never leaks 1.0x LR into
    # engram_uni, and explicit --engram-uni-lr-mult can train engram_uni independently.
    eff_engram_uni_lr_mult = _resolve_effective_engram_uni_lr_mult(
        float(args.engram_lr_mult),
        getattr(args, "engram_uni_lr_mult", None),
    )
    engram_mod = getattr(unwrap_model(model), "engram_table", None)
    if engram_mod is not None:
        for raw_n, p in engram_mod.named_parameters():
            is_uni = raw_n == "engram_uni.weight" or raw_n.endswith(".engram_uni.weight")
            if is_uni:
                if eff_engram_uni_lr_mult == 0.0:
                    p.requires_grad_(False)
            else:
                if float(args.engram_lr_mult) == 0.0:
                    p.requires_grad_(False)

    opt_kw: dict[str, Any] = dict(
        optimizer_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        muon_weight_decay=args.muon_wd,
        engram_lr_mult=args.engram_lr_mult,
        engram_weight_decay=args.engram_wd,
        muon_momentum=args.muon_momentum,
        use_fused_adamw=use_cuda,
        compile_muon_ns=args.compile_optimizer,
        embed_lr_mult=float(getattr(args, "embed_lr_mult", 0.15)),
        engram_ple_lr_mult=float(getattr(args, "engram_ple_lr_mult", 0.1)),
        loop_ctrl_lr_mult=float(getattr(args, "loop_ctrl_lr_mult", 1.0)),
        engram_sparse_adamw=bool(getattr(args, "engram_sparse_adamw", False)),
    )
    _opt_takes_uni_mult = (
        "engram_uni_lr_mult" in inspect.signature(build_optimizer).parameters
    )
    if _opt_takes_uni_mult:
        opt_kw["engram_uni_lr_mult"] = eff_engram_uni_lr_mult
    optimizer = build_optimizer(model, **opt_kw)
    if not _opt_takes_uni_mult:
        _apply_engram_uni_lr_mult_compat(
            optimizer,
            model,
            cfg,
            base_lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            engram_weight_decay=float(args.engram_wd),
            engram_lr_mult=float(args.engram_lr_mult),
            eff_engram_uni_lr_mult=eff_engram_uni_lr_mult,
        )

    # ---- Anti-forgetting anchors (B1) -------------------------------------------------
    l2_sp_lambda = float(getattr(args, "l2_sp_lambda", 0.0))
    l2_anchor_snapshot: Optional[dict[str, torch.Tensor]] = None
    if l2_sp_lambda > 0.0:
        anchor_path = str(getattr(args, "anchor_ckpt", "") or "")
        anchor_sd: Optional[dict[str, Any]] = None
        if anchor_path:
            if args.ckpt and _same_ckpt_path(anchor_path, str(args.ckpt)) and ckpt_payload is not None:
                anchor_sd = dict(ckpt_payload["model_state_dict"])
            else:
                anchor_payload = _safe_torch_load(
                    Path(anchor_path), map_location="cpu", strict=strict_load
                )
                anchor_sd = dict(anchor_payload["model_state_dict"])
        elif ckpt_payload is not None:
            anchor_sd = dict(ckpt_payload["model_state_dict"])
        if anchor_sd is None:
            raise ValueError(
                "--l2-sp-lambda > 0 requires --anchor-ckpt (or --ckpt when starting a "
                "fresh run); resumes must pass --anchor-ckpt explicitly"
            )
        l2_anchor_snapshot = build_l2_sp_anchor_snapshot(model, anchor_sd)
        print(
            f"[sft] L2-SP anchor active: lambda={l2_sp_lambda} "
            f"params={len(l2_anchor_snapshot)} source={anchor_path or args.ckpt}",
            flush=True,
        )

    kl_anchor_weight = float(getattr(args, "kl_anchor_weight", 0.0))
    kl_anchor_ref: Optional[torch.nn.Module] = None
    kl_anchor_ckpt = str(getattr(args, "kl_anchor_ckpt", "") or "")
    kl_anchor_every = max(1, int(getattr(args, "kl_anchor_every", 1)))
    kl_anchor_exclude_special_tokens = bool(
        getattr(args, "kl_anchor_exclude_special_tokens", True)
    )
    kl_anchor_exclude_token_ids: tuple[int, ...] = ()
    if kl_anchor_exclude_special_tokens:
        kl_anchor_exclude_token_ids = tuple(
            sorted(
                {
                    _resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID),
                    _resolve_special_id(tokenizer, "<|im_start|>", QWEN_IM_START_TOKEN_ID),
                    _resolve_special_id(tokenizer, "<|endoftext|>", QWEN_EOT_TOKEN_ID),
                }
            )
        )
    if (
        kl_anchor_weight > 0.0
        and str(getattr(args, "loopcd_mode", "none") or "none") != "none"
        and float(getattr(args, "loopcd_alpha", 0.0)) > 0.0
    ):
        raise ValueError(
            "--kl-anchor-weight cannot be combined with active --loopcd-* "
            "(the KL anchor does not consume LoopCD-guided logits)"
        )
    if kl_anchor_weight > 0.0:
        if not kl_anchor_ckpt:
            raise ValueError("--kl-anchor-weight > 0 requires --kl-anchor-ckpt")
        # Load the frozen reference from its OWN checkpoint config (with loop-slot
        # warm-start when extending max_trained_loops) and disable dropout only
        # on the reference. The student keeps its configured engram_dropout.
        kl_anchor_ref = _build_frozen_ref_model_from_ckpt(
            kl_anchor_ckpt,
            device=device,
            strict_load=strict_load,
            engram_dropout=0.0,
            loop_max=loop_max,
            args=args,
            ref_dtype=(amp_dtype if use_amp else torch.float32),
        )
        print(
            f"[sft] KL anchor active: weight={kl_anchor_weight} "
            f"every={kl_anchor_every} "
            f"effective_weight={kl_anchor_weight * kl_anchor_every} "
            f"mode={getattr(args, 'kl_anchor_mode', 'forward')} "
            f"top_k={int(getattr(args, 'kl_anchor_top_k', 32))} "
            f"ref={kl_anchor_ckpt} ref_cfg=checkpoint "
            f"student_dropout={float(getattr(cfg, 'engram_dropout', 0.0))} "
            f"ref_dropout=0.0 "
            f"exclude_special_tokens={kl_anchor_exclude_special_tokens}",
            flush=True,
        )

    # ---- Online EMA shadow (B3) -------------------------------------------------------
    ema_decay = float(getattr(args, "ema_decay", 0.0))
    ema_eval = bool(getattr(args, "ema_eval", False))
    if ema_eval and ema_decay <= 0.0:
        ema_eval = False
    ema_shadow: Optional[dict[str, torch.Tensor]] = None
    if ema_decay > 0.0:
        if not (0.0 < ema_decay < 1.0):
            raise ValueError(f"--ema-decay must be in (0, 1), got {ema_decay}")
        saved_ema = resume_payload.get("ema_state_dict") if resume_payload is not None else None
        if isinstance(saved_ema, dict) and saved_ema:
            ema_shadow = {}
            active_names = {
                n for n, p in unwrap_model(model).named_parameters() if p.requires_grad
            }
            for n, p in unwrap_model(model).named_parameters():
                if not p.requires_grad:
                    continue
                s = saved_ema.get(n)
                if s is None or tuple(s.shape) != tuple(p.shape):
                    s = p.detach().to(dtype=torch.float32).clone()
                else:
                    s = s.detach().to(device=p.device, dtype=torch.float32).clone()
                ema_shadow[n] = s
            missing = active_names - set(ema_shadow)
            if missing:
                warnings.warn(
                    f"[sft-warn] resumed EMA shadow missing {len(missing)} active param(s); "
                    "initialized from current weights",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            ema_shadow = init_ema_shadow(model)
        print(
            f"[sft] EMA shadow active: decay={ema_decay} params={len(ema_shadow)}",
            flush=True,
        )
        if not ema_eval:
            warnings.warn(
                "--ema-decay maintains an EMA shadow saved as ema_state_dict but does not "
                "load it into model weights; pass --ema-eval to swap EMA weights for final "
                "checkpoint/eval export (live weights are exported otherwise).",
                RuntimeWarning,
                stacklevel=2,
            )

    start_step = 0
    tokens_seen = 0
    if resume_payload is not None:
        saved_opt_sd = resume_payload.get("optimizer_state_dict")
        if not isinstance(saved_opt_sd, dict):
            raise ValueError(
                f"Cannot --resume from checkpoint {resume_path}: missing or invalid 'optimizer_state_dict'"
            )
        opt_resume_status = load_optimizer_state_compat(
            optimizer,
            saved_opt_sd,
            unwrap_model(model),
            saved_model_sd=resume_payload.get("model_state_dict"),
        )
        if scaler.is_enabled() and resume_payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(resume_payload["scaler_state_dict"])
        start_step = int(resume_payload.get("step", 0))
        tokens_seen = int(resume_payload.get("tokens_seen", 0))
        print(
            f"[sft-resume] loaded {resume_path} at step={start_step} opt_state={opt_resume_status}",
            flush=True,
        )

    # Whether the optimizer accepts a device-side found_inf skip flag.
    _step_takes_found_inf = "found_inf" in inspect.signature(optimizer.step).parameters
    _raw_sft_init = unwrap_model(model)
    _oec_fn = getattr(_raw_sft_init, "center_output_embeddings_", None)
    _oec_takes_skip = callable(_oec_fn) and ("skip" in inspect.signature(_oec_fn).parameters)

    effective_compile_mode, _sft_compile_dynamic = _resolve_sft_compile_config(args)
    use_inductor_cudagraphs = (
        use_cuda
        and (not args.no_compile)
        and effective_compile_mode in ("reduce-overhead", "max-autotune")
        and bool(getattr(args, "pack", False))
    )
    # P1-7: keep persistent .grad buffers under Inductor CUDA graphs together
    # with grad accumulation (set_to_none=True frees buffers a captured graph
    # still references across micro-steps) -- mirrors train.py/train_kd.py.
    sft_keep_grads = bool(use_inductor_cudagraphs and args.grad_accum > 1)
    if use_cuda and not args.no_compile:
        # Variable-loop training samples one R in [loop_min, loop_max] per optimizer step.
        # Because stochastic aux_exit is passed as a 0-D tensor, each R compiles at most
        # 2 graphs (with-aux and without-aux) instead of R graphs.
        needed_cache = max(32, (loop_max - loop_min + 1) * 8 + 32)
        torch._dynamo.config.cache_size_limit = max(
            torch._dynamo.config.cache_size_limit, needed_cache
        )
        model = _compile_sft_model(model, args)
        if kl_anchor_ref is not None:
            kl_anchor_ref = _compile_sft_model(kl_anchor_ref, args)

    pack_mode = bool(getattr(args, "pack", False))
    pref_mode = str(getattr(args, "pref_mode", "none") or "none")
    doc_mask_active = bool(getattr(cfg, "use_eot_doc_mask", False))
    if pack_mode and not doc_mask_active:
        warnings.warn(
            "train_sft --pack: sequence packing is enabled WITHOUT document-level attention "
            "masking (model.py applies full causal attention across the whole block), so "
            "tokens of one document attend to previous documents packed into the same "
            "block (cross-document contamination). The default --no-pack yields isolated "
            "per-sample padded batches; pass --use-eot-doc-mask to enable the doc mask.",
            RuntimeWarning,
            stacklevel=2,
        )
        print(
            "[sft-warn] --pack enabled without doc masking: cross-document attention "
            "contamination is possible (default is --no-pack)",
            flush=True,
        )
    elif pack_mode and doc_mask_active:
        print(
            "[sft] --pack with --use-eot-doc-mask: document-block causal attention enabled "
            "using the pack separator as the explicit document boundary.",
            flush=True,
        )
    if pref_mode != "none":
        stream = PreferencePairStream(
            tokenizer,
            args.sft_data,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seed=args.seed,
        )
        prefetcher: Any = _IdentityPrefetcher(stream)
    else:
        stream = PackedSFTStream(
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            jsonl_path=args.sft_data,
            hf_dataset=args.hf_dataset,
            hf_config=args.hf_config,
            hf_split=args.hf_split,
            seed=args.seed,
            pin_memory=use_cuda,
            prefetch_batches=args.prefetch_batches if use_cuda else 0,
            assistant_only=bool(getattr(args, "assistant_only", True)),
            pack=pack_mode,
            pad_multiple=int(getattr(args, "pad_multiple", 64)),
            bucket_window_mult=int(getattr(args, "bucket_window_mult", 8)),
            grad_accum=args.grad_accum,
            append_replay_eos=bool(getattr(args, "append_replay_eos", False)),
        )
        prefetcher = CUDAStreamPrefetcher(stream, device=device, enabled=use_cuda)
    # P1-31: explicit document-boundary token ids for --use-eot-doc-mask.
    doc_boundary_ids = _parse_doc_boundary_token_ids(
        getattr(args, "doc_boundary_token_ids", "")
    )
    if doc_mask_active and pack_mode:
        pack_sep = int(stream.pad_id)
        if doc_boundary_ids:
            if pack_sep not in doc_boundary_ids:
                raise ValueError(
                    f"--pack with --use-eot-doc-mask: the pack separator token id ({pack_sep}) "
                    f"must be included in --doc-boundary-token-ids {doc_boundary_ids}; "
                    "otherwise packed documents would not be separated in the attention mask"
                )
        else:
            doc_boundary_ids = (pack_sep,)
        print(f"[sft] doc-boundary token ids: {doc_boundary_ids}", flush=True)
    if doc_mask_active and not doc_boundary_ids and not cfg.resolved_eot_token_ids():
        raise ValueError(
            "--use-eot-doc-mask requires an explicit --doc-boundary-token-ids or a "
            "checkpoint config with eot_token_id/eot_token_ids"
        )
    if resume_payload is not None:
        if "data_state" in resume_payload:
            stream.load_state_dict(resume_payload["data_state"])
            # The prefetcher was constructed before this load; resync its
            # consumed-state snapshot so probe/accounting sees the resumed cursor.
            if pref_mode == "none" and hasattr(prefetcher, "_last_consumed_state"):
                prefetcher._last_consumed_state = stream.state_dict()
        else:
            warnings.warn(
                "[sft-warn] resume checkpoint has NO data_state; the data stream restarts "
                "from epoch 0 while step/LR/optimizer continue. This can silently change "
                "the data order/epoch accounting.",
                RuntimeWarning,
                stacklevel=2,
            )
            print(
                "[sft-warn] resume checkpoint missing data_state: restarting data stream "
                "from epoch 0",
                flush=True,
            )
    prefetcher = prefetcher if pref_mode != "none" else prefetcher

    if resume_payload is not None:
        rng_state = resume_payload.get("rng_state")
        if rng_state is not None:
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            if "torch" in rng_state:
                torch.set_rng_state(rng_state["torch"])
            if use_cuda and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    last_consumed_state: Any = prefetcher.state_dict()

    def _read_real_tokens_from_state(st: Any) -> int:
        if isinstance(st, dict):
            v = st.get("real_tokens_yielded", 0)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return int(v)
        return 0

    def _consumed_real_tokens() -> int:
        """REAL (non-pad) tokens CONSUMED so far, read from the snapshot of the
        last micro-batch actually trained on (immune to producer-ahead prefetch
        and multi-step startup probes)."""
        return _read_real_tokens_from_state(last_consumed_state)

    # Real-token accounting base for no-pack/pref modes. Skipped non-finite steps
    # never advance tokens_seen (accounted_consumed_real advances past their data).
    real_counter_start = _consumed_real_tokens()
    accounted_consumed_real = real_counter_start
    real_base = (tokens_seen - real_counter_start) if not pack_mode else 0
    real_at_last_log = _consumed_real_tokens()
    # With --no-pack, right-padding must not count against --max-tokens.
    # Estimate real tokens/step over the dataset's actual post-truncation sequence
    # lengths (full local JSONL pass, or a large deterministic reservoir sample for
    # HF streams) instead of the first 4 length-bucketed probe steps, which biased
    # real_per_step low (13,972 vs ~16,707 on stage3a) and scheduled WSD decay too
    # late (total_steps 2147 instead of ~1795).
    pre_pulled: list[tuple[Any, Any]] = []
    real_ratio = 1.0
    probe_real_per_step: Optional[float] = None
    budget_from_real_tokens = (not pack_mode) and args.max_steps <= 0 and args.max_tokens > 0
    # A resumed run reuses the persisted total_steps so the LR schedule does not jump.
    saved_total_steps = None
    saved_max_tokens = None
    if resume_payload is not None:
        raw_saved = resume_payload.get("total_steps")
        if isinstance(raw_saved, (int, float)) and not isinstance(raw_saved, bool):
            saved_total_steps = int(raw_saved)
        raw_mt = resume_payload.get("max_tokens")
        if isinstance(raw_mt, (int, float)) and not isinstance(raw_mt, bool):
            saved_max_tokens = int(raw_mt)
    # Only reuse the persisted schedule when the token budget did not change.
    max_tokens_changed = (
        saved_max_tokens is not None and saved_max_tokens != int(args.max_tokens or 0)
    )
    reuse_saved_total = (
        saved_total_steps is not None
        and saved_total_steps > 0
        and args.max_steps <= 0
        and not max_tokens_changed
    )
    if budget_from_real_tokens and not reuse_saved_total:
        mean_real = 0.0
        est_label = "example"
        est_info: Optional[dict[str, Any]] = None
        if pref_mode != "none" and hasattr(stream, "estimate_real_tokens_per_pair"):
            est_info = stream.estimate_real_tokens_per_pair(
                max_samples=8192, seed=args.seed
            )
            mean_real = float(est_info.get("mean_real_tokens_per_pair", 0.0) or 0.0)
            est_label = "pair"
        elif hasattr(stream, "estimate_real_tokens_per_example"):
            sample_cap = 0 if str(getattr(args, "sft_data", "") or "") else 8192
            est_info = stream.estimate_real_tokens_per_example(
                max_samples=sample_cap, seed=args.seed
            )
            mean_real = float(
                est_info.get("mean_real_tokens_per_example", 0.0) or 0.0
            )
            est_label = "example"
        if mean_real > 0.0:
            probe_real_per_step = (
                mean_real * float(args.batch_size) * float(args.grad_accum)
            )
            print(
                f"[sft] no-pack real-token estimate: mean_real_tok_per_{est_label}="
                f"{mean_real:.2f} real_per_step={probe_real_per_step:.1f} "
                f"over {int(est_info.get('n_valid', 0))} valid {est_label}(s) "
                f"(full_dataset={bool(est_info.get('full_dataset', False))})",
                flush=True,
            )
        else:
            warnings.warn(
                "[sft-warn] real-token estimate found 0 valid examples; falling back "
                "to padded tokens/step for the --max-tokens schedule",
                RuntimeWarning,
                stacklevel=2,
            )
            probe_real_per_step = float(tokens_per_step)
    budget_tokens_per_step = (
        tokens_per_step
        if pack_mode
        else (
            max(1, int(round(probe_real_per_step)))
            if probe_real_per_step is not None and probe_real_per_step > 0.0
            else max(1, int(round(tokens_per_step * real_ratio)))
        )
    )
    total_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, args.max_tokens // budget_tokens_per_step)
    )
    if reuse_saved_total:
        total_steps = saved_total_steps
        print(
            f"[sft-resume] reusing persisted total_steps={total_steps} "
            f"(LR schedule continuity)",
            flush=True,
        )
    # P1-4: in no-pack budget mode the loop may extend past the scheduled steps
    # (LR clamps at its final value) until the REAL token budget is delivered,
    # capped at 2x the scheduled steps as a runaway guard.
    hard_cap_steps = total_steps
    if budget_from_real_tokens:
        hard_cap_steps = total_steps + max(1, total_steps)
    warmup_steps, decay_steps = _resolve_lr_steps(
        total_steps, float(args.warmup_frac), float(args.decay_frac)
    )
    metrics_path = out_dir / "metrics_sft.jsonl"

    print(
        f"[sft] variant={cfg.variant} steps={start_step}->{total_steps} "
        f"seq_len={args.seq_len} loops={loop_min}..{loop_max} "
        f"max_trained_loops={cfg.max_trained_loops} ce_backend={args.ce_backend} "
        f"ckpt={ckpt_mode} device={device} pack={pack_mode} "
        f"budget_tok_per_step={budget_tokens_per_step}",
        flush=True,
    )

    model.train()
    t_log = time.perf_counter()
    tokens_since_log = 0
    loss_history: list[float] = []
    # Pre-allocated 0-D device tensors for compile-friendly stochastic aux_exit selection
    # (prevents Dynamo from specializing one graph per aux_exit index).
    aux_exit_tensors = [
        torch.tensor(i, dtype=torch.long, device=device)
        for i in range(max(1, loop_max))
    ]

    last_step = start_step  # P1-6: actual last TRAINED step (not total_steps)
    try:
        wsd_decay_shape = str(getattr(args, "wsd_decay_shape", "linear"))
        loop_schedule = str(getattr(args, "loop_schedule", "uniform"))
        keep_decay_ckpts = bool(getattr(args, "keep_decay_ckpts", False))
        decay_start_step = (
            (max(warmup_steps, total_steps - decay_steps))
            if args.lr_schedule == "wsd"
            else total_steps + 1
        )
        loopcd_mode = str(getattr(args, "loopcd_mode", "none") or "none")
        loopcd_alpha = float(getattr(args, "loopcd_alpha", 0.0))
        loopcd_early_raw = str(getattr(args, "loopcd_early_loop", "1"))
        loopcd_early_arg: int | str = (
            "mid" if loopcd_early_raw == "mid" else int(loopcd_early_raw)
        )
        aux_exit_every = max(1, int(getattr(args, "aux_exit_every", 1)))
        aux_exit_weight = float(getattr(args, "aux_exit_weight", 0.1))
        aux_self_distill_weight = float(getattr(args, "aux_self_distill_weight", 0.0))
        loop_margin_rank_weight = float(
            getattr(args, "loop_margin_rank_weight", 0.0)
        )
        loop_margin_rank_margin = float(
            getattr(args, "loop_margin_rank_margin", 0.05)
        )
        loop_micro_r_cycling = bool(
            getattr(args, "loop_micro_r_cycling", False)
        )
        loopcd_stop_grad_early = bool(
            getattr(args, "loopcd_stop_grad_early", True)
        )
        pref_logprob_chunk_size = max(
            1, int(getattr(args, "pref_logprob_chunk_size", 128))
        )
        pref_ref_cache_size = int(getattr(args, "pref_ref_cache_size", 4096))
        deep_supervision = str(args.deep_supervision)
        kl_anchor_active = kl_anchor_ref is not None and kl_anchor_weight > 0.0
        kl_anchor_every = max(1, int(getattr(args, "kl_anchor_every", 1)))
        kl_anchor_mode = str(getattr(args, "kl_anchor_mode", "forward"))
        kl_anchor_top_k = int(getattr(args, "kl_anchor_top_k", 32))
        pref_mode_s = pref_mode
        pref_beta = float(args.pref_beta)
        pref_gamma = float(args.pref_gamma)
        pref_sft_weight = float(args.pref_sft_weight)
        pref_lambda = float(getattr(args, "pref_lambda", 0.1))
        pref_ref_model: Optional[torch.nn.Module] = None
        pref_ref_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        pref_ref_ckpt_s = str(getattr(args, "pref_ref_ckpt", "") or "")
        pref_ref_source = "none"
        if pref_mode_s == "dpo":
            if resume_payload is not None:
                saved_pref_ref = str(resume_payload.get("pref_ref_ckpt", "") or "")
                if not pref_ref_ckpt_s:
                    raise ValueError(
                        "--pref-mode dpo --resume requires an explicit --pref-ref-ckpt"
                    )
                if saved_pref_ref and not _same_ckpt_path(saved_pref_ref, pref_ref_ckpt_s):
                    raise ValueError(
                        f"DPO resume --pref-ref-ckpt {pref_ref_ckpt_s!r} does not match "
                        f"the saved reference {saved_pref_ref!r}; refusing to reset the "
                        "DPO reference silently"
                    )
            if pref_ref_ckpt_s:
                pref_ref_model = _build_frozen_ref_model_from_ckpt(
                    pref_ref_ckpt_s,
                    device=device,
                    strict_load=strict_load,
                    engram_dropout=0.0,
                    loop_max=loop_max,
                    args=args,
                )
                pref_ref_source = pref_ref_ckpt_s
            else:
                # Default DPO reference = the initialized policy snapshot (matches
                # GRPO's default ref == starting checkpoint); cached per pair.
                pref_ref_model = _build_frozen_ref_model_from_ckpt_state(
                    model, cfg, device=device
                )
                pref_ref_source = "initial_policy"
            print(
                f"[sft-pref] mode=dpo beta={pref_beta} sft_weight={pref_sft_weight} "
                f"ref={pref_ref_source} ref_dropout=0.0 ref_eval=true "
                f"student_dropout={float(getattr(cfg, 'engram_dropout', 0.0))}",
                flush=True,
            )
        elif pref_mode_s != "none":
            print(
                f"[sft-pref] mode={pref_mode_s} beta={pref_beta} gamma={pref_gamma} "
                f"sft_weight={pref_sft_weight} lambda={pref_lambda} "
                f"student_dropout={float(getattr(cfg, 'engram_dropout', 0.0))}",
                flush=True,
            )
        doc_boundary_kw = (
            tuple(int(x) for x in doc_boundary_ids)
            if (doc_mask_active and doc_boundary_ids)
            else None
        )
        ema_applied_to_weights = False

        # P1-13: Pre-bucket compile warmup across [loop_min, loop_max] with Wave 4 B-3
        # EMA snapshot/restore so AOTAutogradCache hits cleanly on step 1.
        if (
            use_cuda
            and (not args.no_compile)
            and pref_mode_s == "none"
            and (not bool(getattr(args, "no_prebucket_warmup", False)))
        ):
            _run_sft_prebucket_warmup(
                model,
                optimizer,
                cfg,
                device=device,
                autocast_ctx=autocast_ctx,
                seq_len=int(args.seq_len),
                batch_size=int(args.batch_size),
                loop_min=loop_min,
                loop_max=loop_max,
                deep_supervision=deep_supervision,
                aux_exit_tensors=aux_exit_tensors,
                aux_exit_weight=aux_exit_weight,
                aux_self_distill_weight=aux_self_distill_weight,
                loopcd_mode=loopcd_mode,
                loopcd_alpha=loopcd_alpha,
                loopcd_early_arg=loopcd_early_arg,
                loopcd_stop_grad_early=loopcd_stop_grad_early,
                loop_margin_rank_weight=loop_margin_rank_weight,
                loop_margin_rank_margin=loop_margin_rank_margin,
                return_final_hidden=kl_anchor_active,
                doc_boundary_kw=doc_boundary_kw,
                sft_keep_grads=sft_keep_grads,
                use_inductor_cudagraphs=use_inductor_cudagraphs,
                kl_anchor_ref=kl_anchor_ref if kl_anchor_active else None,
                kl_ref_compute_dtype=(amp_dtype if use_amp else torch.float32),
            )

        # Device-side zero-sync step accounting for found_inf-capable optimizers (P1-13).
        device_side_skip = _step_takes_found_inf and (not scaler.is_enabled())
        tokens_seen_base = int(tokens_seen)
        good_tokens_t = torch.zeros((), dtype=torch.int64, device=device)
        good_tokens_since_log_t = torch.zeros((), dtype=torch.int64, device=device)
        skipped_steps_t = torch.zeros((), dtype=torch.int64, device=device)
        host_scaler_skips = 0
        tokens_upper_bound = int(tokens_seen)

        def _extra_ckpt_meta() -> dict[str, Any]:
            meta: dict[str, Any] = {
                "loop_range": {"min": loop_min, "max": loop_max},
                "total_steps": total_steps,
                "max_tokens": int(args.max_tokens or 0),
                **sft_fp8_meta,
            }
            stage_val = getattr(args, "stage_tag", "") or (
                str(resume_payload.get("stage", "")) if resume_payload is not None else ""
            )
            if stage_val:
                meta["stage"] = stage_val
            if init_from_meta:
                meta["init_from"] = init_from_meta
            if ema_shadow is not None:
                meta["ema_decay"] = ema_decay
                meta["ema_state_dict"] = save_ema_state(ema_shadow)
            meta["ema_meta"] = {
                "decay": ema_decay,
                "shadow_saved": ema_shadow is not None,
                "eval_applied": bool(ema_applied_to_weights),
                "ema_eval": bool(ema_eval),
            }
            loop_recipe = {
                "min_loops": int(loop_min),
                "max_loops": int(loop_max),
                "max_trained_loops": int(cfg.max_trained_loops),
                "loop_schedule": str(loop_schedule),
                "loop_micro_r_cycling": bool(loop_micro_r_cycling),
                "deep_supervision": str(deep_supervision),
                "aux_exit_every": int(aux_exit_every),
                "aux_exit_weight": float(aux_exit_weight),
                "aux_self_distill_weight": float(aux_self_distill_weight),
                "loop_margin_rank_weight": float(loop_margin_rank_weight),
                "loop_margin_rank_margin": float(loop_margin_rank_margin),
                "loopcd_mode": str(loopcd_mode),
                "loopcd_alpha": float(loopcd_alpha),
                "loopcd_early_loop": str(loopcd_early_raw),
                "loopcd_stop_grad_early": bool(loopcd_stop_grad_early),
                "conformal_decay_floor": float(
                    getattr(cfg, "conformal_decay_floor", 0.0)
                ),
                "engram_loop_depth_decay": float(
                    getattr(cfg, "engram_loop_depth_decay", 0.35)
                ),
                "engram_pre_coda_loop_decay": getattr(
                    cfg, "engram_pre_coda_loop_decay", None
                ),
                "r_min_sup": int(getattr(cfg, "r_min_sup", 0)),
                "loop_ctrl_lr_mult": float(
                    getattr(args, "loop_ctrl_lr_mult", 1.0)
                ),
                "use_fused_conformal_g2": bool(
                    getattr(cfg, "use_fused_conformal_g2", False)
                ),
            }
            meta["loop_recipe"] = loop_recipe
            # Flatten key recipe fields at top level for existing consumers.
            meta.update(
                {
                    "loop_schedule": loop_recipe["loop_schedule"],
                    "loop_micro_r_cycling": loop_recipe["loop_micro_r_cycling"],
                    "deep_supervision": loop_recipe["deep_supervision"],
                    "aux_exit_every": loop_recipe["aux_exit_every"],
                    "aux_exit_weight": loop_recipe["aux_exit_weight"],
                    "aux_self_distill_weight": loop_recipe[
                        "aux_self_distill_weight"
                    ],
                    "loop_margin_rank_weight": loop_recipe[
                        "loop_margin_rank_weight"
                    ],
                    "loop_margin_rank_margin": loop_recipe[
                        "loop_margin_rank_margin"
                    ],
                    "loopcd_mode": loop_recipe["loopcd_mode"],
                    "loopcd_alpha": loop_recipe["loopcd_alpha"],
                    "loopcd_early_loop": loop_recipe["loopcd_early_loop"],
                    "loopcd_stop_grad_early": loop_recipe[
                        "loopcd_stop_grad_early"
                    ],
                }
            )
            meta["kl_anchor_meta"] = {
                "weight": float(kl_anchor_weight),
                "every": int(kl_anchor_every),
                "effective_weight": float(kl_anchor_weight * kl_anchor_every),
                "mode": str(kl_anchor_mode),
                "top_k": int(kl_anchor_top_k),
                "ckpt": str(kl_anchor_ckpt),
                "active": bool(kl_anchor_active),
                "exclude_special_tokens": bool(kl_anchor_exclude_special_tokens),
                "exclude_token_ids": [
                    int(x) for x in kl_anchor_exclude_token_ids
                ],
                "student_dropout": float(
                    getattr(cfg, "engram_dropout", 0.0)
                ),
                "ref_dropout": 0.0,
                "dropout": 0.0,
            }
            meta.update(
                {
                    "kl_anchor_weight": float(kl_anchor_weight),
                    "kl_anchor_every": int(kl_anchor_every),
                    "kl_anchor_mode": str(kl_anchor_mode),
                    "kl_anchor_top_k": int(kl_anchor_top_k),
                    "kl_anchor_ckpt": str(kl_anchor_ckpt),
                }
            )
            if pref_mode_s != "none":
                pref_meta = {
                    "mode": str(pref_mode_s),
                    "beta": float(pref_beta),
                    "gamma": float(pref_gamma),
                    "sft_weight": float(pref_sft_weight),
                    "lambda": float(pref_lambda),
                    "ref_ckpt": str(pref_ref_ckpt_s),
                    "ref_source": str(pref_ref_source),
                    "student_dropout": float(
                        getattr(cfg, "engram_dropout", 0.0)
                    ),
                    "ref_dropout": 0.0,
                    "dropout": 0.0,
                    "eval": True,
                    "logprob_chunk_size": int(pref_logprob_chunk_size),
                }
                meta["pref_meta"] = pref_meta
                meta.update(
                    {
                        "pref_mode": pref_meta["mode"],
                        "pref_beta": pref_meta["beta"],
                        "pref_gamma": pref_meta["gamma"],
                        "pref_sft_weight": pref_meta["sft_weight"],
                        "pref_lambda": pref_meta["lambda"],
                        "pref_ref_ckpt": pref_meta["ref_ckpt"],
                    }
                )
            return meta

        for step in range(start_step + 1, hard_cap_steps + 1):
            if budget_from_real_tokens:
                if device_side_skip and tokens_upper_bound >= args.max_tokens:
                    tokens_seen = tokens_seen_base + int(good_tokens_t.item())
                if tokens_seen >= args.max_tokens:
                    break
                if step == total_steps + 1:
                    print(
                        f"[sft] real-token budget not yet delivered "
                        f"({tokens_seen}/{args.max_tokens}); extending past the "
                        f"scheduled {total_steps} steps (LR clamped at schedule end)",
                        flush=True,
                    )
            last_step = step
            optimizer.zero_grad(set_to_none=not sft_keep_grads)
            step_ema_snap = (
                _snapshot_engram_ema_buffers(model) if sft_update_engram_ema else None
            )
            accum_loss = torch.zeros((), dtype=torch.float32, device=device)
            if cfg.is_looped:
                if loop_micro_r_cycling:
                    step_num_loops: Optional[int] = _cycle_micro_loops(
                        loop_min,
                        loop_max,
                        (step - 1) * max(1, args.grad_accum),
                    )
                else:
                    step_num_loops = _sample_step_loops(
                        loop_min, loop_max, step, total_steps, schedule=loop_schedule
                    )
            else:
                step_num_loops = None

            is_log_step = (
                step % args.log_every == 0
                or step == start_step + 1
                or step == total_steps
                or step == hard_cap_steps
            )

            micro_batches = []
            while pre_pulled and len(micro_batches) < args.grad_accum:
                mb_item, st_item = pre_pulled.pop(0)
                micro_batches.append(mb_item)
                last_consumed_state = st_item
            while len(micro_batches) < args.grad_accum:
                micro_batches.append(prefetcher.next_batch())
                last_consumed_state = prefetcher.state_dict()

            # LR schedule progress advances with max(step_progress, token_progress)
            # when --max-tokens is the active budget. Project this step's real
            # tokens (already consumed from the prefetcher above) so the final
            # budget step reaches token_progress=1.0 and WSD anneals exactly to
            # min_lr. When --max-steps > 0 is the explicit budget, ignore the
            # preset --max-tokens so WSD does not decay prematurely.
            if pack_mode:
                tokens_after_step = (
                    (tokens_upper_bound if device_side_skip else tokens_seen)
                    + tokens_per_step
                )
            else:
                projected_consumed = _consumed_real_tokens()
                projected_delta = max(0, projected_consumed - accounted_consumed_real)
                tokens_after_step = (
                    (tokens_upper_bound if device_side_skip else tokens_seen)
                    + projected_delta
                )
            lr_step = _effective_lr_step(
                step - 1,
                total_steps,
                tokens_after_step,
                int(args.max_tokens or 0),
                max_steps=int(getattr(args, "max_steps", 0) or 0),
            )
            lr_mult = get_lr_multiplier(
                args.lr_schedule,
                lr_step,
                total_steps,
                warmup_steps,
                decay_steps,
                args.min_lr_ratio,
                wsd_decay_shape=wsd_decay_shape,
            )
            for group in optimizer.param_groups:
                group["lr"] = float(group.get("base_lr", args.lr)) * lr_mult
            group_lrs = {
                str(g.get("name", f"group{i}")): float(g["lr"])
                for i, g in enumerate(optimizer.param_groups)
            }

            step_aux_exit_last = -1
            step_exit_losses_last: list[torch.Tensor] = []
            step_micro_loops: list[int] = []
            step_margin_rank_raw_t = torch.zeros((), dtype=torch.float32, device=device)
            step_kl_anchor_loss_sum_t = torch.zeros((), dtype=torch.float32, device=device)
            step_kl_anchor_mb_weight_sum_t = torch.zeros((), dtype=torch.float32, device=device)
            step_kl_anchor_weight_effective = 0.0
            step_kl_anchor_grad_norm = 0.0
            step_kl_anchor_applied = 0

            if pref_mode_s != "none":
                # Offline preference training (DPO / SimPO / ORPO): each micro-batch
                # is a list of encoded prompt/chosen/rejected pairs.
                for micro_idx, mb_pairs in enumerate(micro_batches):
                    if use_inductor_cudagraphs:
                        torch.compiler.cudagraph_mark_step_begin()
                    if cfg.is_looped:
                        mb_num_loops: Optional[int] = (
                            _cycle_micro_loops(
                                loop_min,
                                loop_max,
                                (step - 1) * max(1, args.grad_accum) + micro_idx,
                            )
                            if loop_micro_r_cycling
                            else step_num_loops
                        )
                        step_micro_loops.append(int(mb_num_loops))
                    else:
                        mb_num_loops = None
                    denom = float(max(1, len(mb_pairs))) * float(
                        max(1, args.grad_accum)
                    )
                    micro_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
                    for pair in mb_pairs:
                        p_ids = pair["prompt_ids"]
                        w_ids = pair["chosen_ids"]
                        l_ids = pair["rejected_ids"]
                        with autocast_ctx():
                            lp_w_tok = _completion_logprobs_from_model(
                                model,
                                p_ids,
                                w_ids,
                                num_loops=mb_num_loops,
                                temperature=1.0,
                                logprob_chunk_size=pref_logprob_chunk_size,
                            )
                            lp_l_tok = _completion_logprobs_from_model(
                                model,
                                p_ids,
                                l_ids,
                                num_loops=mb_num_loops,
                                temperature=1.0,
                                logprob_chunk_size=pref_logprob_chunk_size,
                            )
                            lp_w = lp_w_tok.sum()
                            lp_l = lp_l_tok.sum()
                            if pref_mode_s == "dpo":
                                assert pref_ref_model is not None
                                key = (
                                    tuple(p_ids),
                                    tuple(w_ids),
                                    tuple(l_ids),
                                    mb_num_loops,
                                )
                                cached_ref = pref_ref_cache.get(key)
                                if cached_ref is None:
                                    ref_mod = pref_ref_model
                                    with torch.no_grad(), autocast_ctx():
                                        ref_w = _completion_logprobs_from_model(
                                            ref_mod,
                                            p_ids,
                                            w_ids,
                                            num_loops=mb_num_loops,
                                            temperature=1.0,
                                            logprob_chunk_size=pref_logprob_chunk_size,
                                        ).sum().detach()
                                        ref_l = _completion_logprobs_from_model(
                                            ref_mod,
                                            p_ids,
                                            l_ids,
                                            num_loops=mb_num_loops,
                                            temperature=1.0,
                                            logprob_chunk_size=pref_logprob_chunk_size,
                                        ).sum().detach()
                                    cached_ref = (ref_w, ref_l)
                                    if pref_ref_cache_size > 0:
                                        if len(pref_ref_cache) >= pref_ref_cache_size:
                                            pref_ref_cache.pop(
                                                next(iter(pref_ref_cache))
                                            )
                                        pref_ref_cache[key] = cached_ref
                                pair_loss = dpo_loss(
                                    lp_w,
                                    lp_l,
                                    cached_ref[0].to(lp_w.device),
                                    cached_ref[1].to(lp_w.device),
                                    beta=pref_beta,
                                )
                                if pref_sft_weight > 0.0:
                                    pair_loss = pair_loss + pref_sft_weight * (
                                        -lp_w / max(1, len(w_ids))
                                    )
                            elif pref_mode_s == "simpo":
                                pair_loss = simpo_loss(
                                    lp_w,
                                    lp_l,
                                    beta=pref_beta,
                                    gamma=pref_gamma,
                                    chosen_len=len(w_ids),
                                    rejected_len=len(l_ids),
                                    sft_weight=pref_sft_weight,
                                )
                            else:  # orpo
                                pair_loss = orpo_loss(
                                    lp_w,
                                    lp_l,
                                    beta=pref_beta,
                                    sft_weight=pref_sft_weight,
                                    pref_weight=pref_lambda,
                                    chosen_len=len(w_ids),
                                    rejected_len=len(l_ids),
                                )
                        scaled_pair_loss = pair_loss / denom
                        if scaler.is_enabled():
                            scaler.scale(scaled_pair_loss).backward()
                        else:
                            scaled_pair_loss.backward()
                        micro_loss_sum.add_(pair_loss.detach().float() / denom)
                    accum_loss.add_(micro_loss_sum)
            else:
                micro_valid_counts = [
                    (y_mb != -100).sum().to(torch.float32) for _, y_mb in micro_batches
                ]
                step_valid_total = torch.stack(micro_valid_counts).sum().clamp(min=1.0)

                for micro_idx, ((x, y), n_valid_mb) in enumerate(
                    zip(micro_batches, micro_valid_counts)
                ):
                    global_micro = (step - 1) * args.grad_accum + micro_idx
                    if cfg.is_looped:
                        assert step_num_loops is not None
                        mb_num_loops = (
                            _cycle_micro_loops(
                                loop_min,
                                loop_max,
                                (step - 1) * max(1, args.grad_accum) + micro_idx,
                            )
                            if loop_micro_r_cycling
                            else int(step_num_loops)
                        )
                        step_micro_loops.append(int(mb_num_loops))
                        if (
                            loop_margin_rank_weight > 0.0
                            and deep_supervision == "stochastic"
                        ):
                            aux_exit_idx = _adjacent_aux_exit_index(
                                cfg, int(mb_num_loops)
                            )
                        else:
                            aux_exit_idx = _sample_aux_exit_index(
                                cfg,
                                deep_supervision,
                                int(mb_num_loops),
                                global_micro,
                                aux_exit_every=aux_exit_every,
                            )
                        aux_exit_arg: int | torch.Tensor = (
                            aux_exit_tensors[aux_exit_idx] if aux_exit_idx >= 0 else -1
                        )
                        step_aux_exit_last = aux_exit_idx
                    else:
                        mb_num_loops = None
                        aux_exit_idx = -1
                        aux_exit_arg = -1
                        step_aux_exit_last = -1

                    if use_inductor_cudagraphs:
                        torch.compiler.cudagraph_mark_step_begin()

                    mb_weight = n_valid_mb / step_valid_total
                    # Gate on the OPTIMIZER step (not per-microbatch index): on an
                    # active KL step every microbatch contributes KL scaled by
                    # kl_anchor_every * mb_weight * kl_anchor_weight, giving an
                    # average per-step weight of kl_anchor_weight.
                    apply_kl_anchor = (
                        kl_anchor_active and (step % kl_anchor_every == 0)
                    )
                    if deep_supervision == "stochastic":
                        sd_active = aux_exit_idx >= 0
                    else:
                        sd_active = deep_supervision == "full"
                    sd_w = aux_self_distill_weight if sd_active else 0.0
                    anchor_grad_loss: Optional[torch.Tensor] = None
                    anchor_grad_hidden: Optional[torch.Tensor] = None
                    with autocast_ctx():
                        if cfg.is_looped:
                            fwd_kw: dict[str, Any] = dict(
                                targets=y,
                                num_loops=mb_num_loops,
                                deep_supervision=deep_supervision,
                                aux_exit=aux_exit_arg,
                                aux_exit_weight=aux_exit_weight,
                                aux_self_distill_weight=sd_w,
                                loopcd_mode=loopcd_mode,
                                loopcd_alpha=loopcd_alpha,
                                loopcd_early_loop=loopcd_early_arg,
                                loopcd_stop_grad_early=loopcd_stop_grad_early,
                            )
                            if loop_margin_rank_weight > 0.0:
                                fwd_kw["margin_rank_weight"] = (
                                    loop_margin_rank_weight
                                )
                                fwd_kw["margin_rank_margin"] = (
                                    loop_margin_rank_margin
                                )
                            # P1-13: keep return_final_hidden constant across steps
                            # whenever kl_anchor_active so Inductor compiles half as
                            # many graphs when kl_anchor_every > 1.
                            if kl_anchor_active:
                                fwd_kw["return_final_hidden"] = True
                            if doc_boundary_kw is not None:
                                fwd_kw["doc_boundary_token_ids"] = doc_boundary_kw
                            out = model(x, **fwd_kw)
                        else:
                            fwd_kw = dict(targets=y)
                            if kl_anchor_active:
                                fwd_kw["return_final_hidden"] = True
                            if doc_boundary_kw is not None:
                                fwd_kw["doc_boundary_token_ids"] = doc_boundary_kw
                            out = model(x, **fwd_kw)
                        loss = out.loss * mb_weight
                        if apply_kl_anchor:
                            assert kl_anchor_ref is not None
                            if getattr(out, "final_hidden", None) is None:
                                raise ValueError(
                                    "KL anchor requires model forward to return final_hidden"
                                )
                            anchor_loss = compute_kl_anchor_loss(
                                model,
                                kl_anchor_ref,
                                x,
                                y,
                                out.final_hidden,
                                getattr(out, "final_quad_hidden", None),
                                num_loops=mb_num_loops,
                                top_k=kl_anchor_top_k,
                                mode=kl_anchor_mode,
                                chunk_size=min(int(cfg.ce_chunk_size), 1024),
                                device=device,
                                doc_boundary_token_ids=doc_boundary_kw,
                                exclude_special_tokens=kl_anchor_exclude_special_tokens,
                                exclude_special_token_ids=(
                                    kl_anchor_exclude_token_ids
                                    if kl_anchor_exclude_special_tokens
                                    else None
                                ),
                                compute_dtype=(amp_dtype if use_amp else torch.float32),
                            )
                            anchor_eff_w = (
                                kl_anchor_weight * float(kl_anchor_every)
                            )
                            loss = loss + anchor_loss * mb_weight * anchor_eff_w
                            # P1-13: accumulate KL metrics as GPU tensors (0 host syncs).
                            step_kl_anchor_loss_sum_t.add_(
                                anchor_loss.detach().float() * mb_weight
                            )
                            step_kl_anchor_mb_weight_sum_t.add_(mb_weight)
                            step_kl_anchor_weight_effective = float(anchor_eff_w)
                            step_kl_anchor_applied += 1
                            # P1-13: gate extra autograd.grad diagnostic to micro_idx==0.
                            if is_log_step and micro_idx == 0 and anchor_loss.requires_grad:
                                anchor_grad_loss = anchor_loss
                                anchor_grad_hidden = out.final_hidden
                        if (
                            loop_margin_rank_weight > 0.0
                            and getattr(out, "margin_rank_loss", None) is not None
                        ):
                            step_margin_rank_raw_t.add_(
                                (
                                    out.margin_rank_loss.detach().float()
                                    / float(loop_margin_rank_weight)
                                )
                                * mb_weight
                            )
                        if is_log_step and getattr(out, "exit_losses", None):
                            step_exit_losses_last = list(out.exit_losses)

                    if (
                        anchor_grad_loss is not None
                        and anchor_grad_hidden is not None
                    ):
                        try:
                            ag = torch.autograd.grad(
                                anchor_grad_loss,
                                anchor_grad_hidden,
                                retain_graph=True,
                                allow_unused=True,
                            )[0]
                            if ag is not None:
                                step_kl_anchor_grad_norm += float(
                                    ag.detach().float().norm().item()
                                )
                        except RuntimeError:
                            pass

                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    accum_loss.add_(out.loss.detach().float() * mb_weight)

            # ---- Grad clip (+ L2-SP anchor before clip) and unified skip semantics ----
            step_nonfinite: Optional[torch.Tensor] = None
            total_norm: Optional[torch.Tensor] = None
            unscaled = False
            if l2_anchor_snapshot is not None and l2_sp_lambda > 0.0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    unscaled = True
                apply_l2_sp_anchor_grad(model, l2_anchor_snapshot, l2_sp_lambda)
            if args.grad_clip > 0:
                if scaler.is_enabled() and not unscaled:
                    scaler.unscale_(optimizer)
                    unscaled = True
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                step_nonfinite = ~torch.isfinite(total_norm.detach().float().reshape(()))
            else:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if grads:
                    total_norm = torch.linalg.vector_norm(
                        torch.stack(
                            [torch.linalg.vector_norm(g.detach().float()) for g in grads]
                        )
                    )
                    step_nonfinite = ~torch.isfinite(total_norm.detach().float().reshape(()))

            if pack_mode:
                step_tok_delta = int(tokens_per_step)
            else:
                cur_consumed = _consumed_real_tokens()
                step_tok_delta = max(0, cur_consumed - accounted_consumed_real)
                accounted_consumed_real = cur_consumed

            cached_loss_val: Optional[float] = None
            cached_grad_norm_raw: Optional[float] = None
            cached_kl_loss_sum: float = 0.0
            cached_kl_mb_w_sum: float = 0.0
            cached_margin_rank_raw: float = 0.0
            sft_step_skipped = False
            raw_model = unwrap_model(model)

            if device_side_skip:
                # P1-13: wire _step_takes_found_inf -> optimizer.step(found_inf=...)
                # so non-log steps execute with zero host syncs while remaining exact
                # no-ops on params, optimizer state, quad_c_det, OEC, EMA, and tokens.
                optimizer.step(found_inf=step_nonfinite)
                if step_nonfinite is not None:
                    skipped_steps_t.add_(step_nonfinite.to(dtype=torch.int64))
                    step_good_tok = torch.where(
                        step_nonfinite,
                        torch.zeros((), dtype=torch.int64, device=device),
                        torch.tensor(step_tok_delta, dtype=torch.int64, device=device),
                    )
                else:
                    step_good_tok = torch.tensor(
                        step_tok_delta, dtype=torch.int64, device=device
                    )
                good_tokens_t.add_(step_good_tok)
                good_tokens_since_log_t.add_(step_good_tok)
                tokens_upper_bound += step_tok_delta
                if getattr(raw_model, "quad_c_det", None) is not None:
                    raw_model.project_quad_c_det_(skip=step_nonfinite)
                if bool(getattr(cfg, "use_oec", False)) and hasattr(
                    raw_model, "center_output_embeddings_"
                ):
                    if _oec_takes_skip:
                        raw_model.center_output_embeddings_(skip=step_nonfinite)
                    else:
                        raw_model.center_output_embeddings_()
                if sft_update_engram_ema and step_ema_snap is not None:
                    _restore_engram_ema_buffers(
                        model, step_ema_snap, only_if=step_nonfinite
                    )
                if ema_shadow is not None:
                    update_ema_shadow(
                        ema_shadow, model, ema_decay, skip=step_nonfinite
                    )
                # Wave 4 #18.3: refresh cached FP8 weights unconditionally on
                # device-side found_inf steps (idempotent when skipped).
                if args.fp8:
                    refresh_fp8_weights(model)
            else:
                nonfinite_flag = (
                    bool(step_nonfinite.item()) if step_nonfinite is not None else False
                )
                if nonfinite_flag:
                    print(
                        f"[sft-warn] step={step} non-finite grad_norm; skipping optimizer step "
                        "(optimizer state and tokens_seen not advanced)",
                        flush=True,
                    )
                    sft_step_skipped = True
                    host_scaler_skips += 1
                    if getattr(raw_model, "quad_c_det", None) is not None:
                        raw_model.project_quad_c_det_(skip=step_nonfinite)
                    if sft_update_engram_ema and step_ema_snap is not None:
                        _restore_engram_ema_buffers(model, step_ema_snap)
                else:
                    if scaler.is_enabled():
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() < scale_before:
                            sft_step_skipped = True
                            host_scaler_skips += 1
                    else:
                        optimizer.step()
                    if sft_step_skipped:
                        if sft_update_engram_ema and step_ema_snap is not None:
                            _restore_engram_ema_buffers(model, step_ema_snap)
                    else:
                        if getattr(raw_model, "quad_c_det", None) is not None:
                            raw_model.project_quad_c_det_()
                        # P0-5: Output Embedding Centering (arXiv:2601.02031) after every
                        # non-skipped optimizer step, before EMA shadow and FP8 refresh.
                        if bool(getattr(cfg, "use_oec", False)) and hasattr(
                            raw_model, "center_output_embeddings_"
                        ):
                            if _oec_takes_skip:
                                raw_model.center_output_embeddings_(skip=step_nonfinite)
                            else:
                                raw_model.center_output_embeddings_()
                        if ema_shadow is not None:
                            update_ema_shadow(ema_shadow, model, ema_decay)
                if sft_step_skipped:
                    optimizer.zero_grad(set_to_none=not sft_keep_grads)
                if args.fp8 and not sft_step_skipped:
                    refresh_fp8_weights(model)
                if not sft_step_skipped:
                    tokens_seen += step_tok_delta
                    tokens_since_log += step_tok_delta
                    tokens_upper_bound += step_tok_delta

            if is_log_step:
                # Single fused D2H transfer for log-step readout (loss, grad_norm,
                # skip status, KL metrics, margin-rank, token counters).
                gn_t = (
                    total_norm.detach().float().reshape(())
                    if total_norm is not None
                    else torch.tensor(float("nan"), dtype=torch.float32, device=device)
                )
                nf_t = (
                    step_nonfinite.detach().float().reshape(())
                    if step_nonfinite is not None
                    else torch.zeros((), dtype=torch.float32, device=device)
                )
                log_scalars = torch.stack(
                    (
                        accum_loss.detach().float().reshape(()),
                        gn_t,
                        nf_t,
                        step_kl_anchor_loss_sum_t.detach().float().reshape(()),
                        step_kl_anchor_mb_weight_sum_t.detach().float().reshape(()),
                        step_margin_rank_raw_t.detach().float().reshape(()),
                    )
                ).tolist()
                cached_loss_val = float(log_scalars[0])
                if total_norm is not None:
                    cached_grad_norm_raw = float(log_scalars[1])
                cached_kl_loss_sum = float(log_scalars[3])
                cached_kl_mb_w_sum = float(log_scalars[4])
                cached_margin_rank_raw = float(log_scalars[5])
                if device_side_skip:
                    if bool(log_scalars[2] > 0.5):
                        sft_step_skipped = True
                        print(
                            f"[sft-warn] step={step} non-finite grad_norm; optimizer step "
                            "skipped device-side (optimizer state and tokens_seen not advanced)",
                            flush=True,
                        )
                    tok_pair = torch.stack(
                        (good_tokens_t, good_tokens_since_log_t, skipped_steps_t)
                    ).tolist()
                    tokens_seen = tokens_seen_base + int(tok_pair[0])
                    tokens_upper_bound = tokens_seen
                    tokens_since_log = int(tok_pair[1])
                    good_tokens_since_log_t.zero_()

                loss_val = cached_loss_val
                if not sft_step_skipped:
                    loss_history.append(loss_val)
                dt = max(1e-6, time.perf_counter() - t_log)
                tok_s = tokens_since_log / dt
                cur_lr = optimizer.param_groups[0]["lr"]
                grad_norm_v: Optional[float] = None
                if cached_grad_norm_raw is not None:
                    grad_norm_v = (
                        cached_grad_norm_raw if math.isfinite(cached_grad_norm_raw) else None
                    )
                clip_coef_v: Optional[float] = None
                if args.grad_clip > 0 and grad_norm_v is not None:
                    clip_coef_v = min(1.0, float(args.grad_clip) / max(grad_norm_v, 1e-12))
                exit_l = [
                    round(float(t.detach().float().item()), 4)
                    for t in step_exit_losses_last
                ]
                kl_anchor_loss_metric = (
                    cached_kl_loss_sum / cached_kl_mb_w_sum
                    if cached_kl_mb_w_sum > 0.0
                    else 0.0
                )
                rec = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "sft_loss": round(loss_val, 4),
                    "num_loops": step_num_loops if step_num_loops is not None else 1,
                    "num_loops_per_micro": list(step_micro_loops),
                    "micro_num_loops": list(step_micro_loops),
                    "lr": cur_lr,
                    "tok_s": round(tok_s, 1),
                    "grad_norm": (round(grad_norm_v, 6) if grad_norm_v is not None else None),
                    "clip_coef": (round(clip_coef_v, 6) if clip_coef_v is not None else None),
                    "epoch": int(getattr(stream, "epoch", 0)),
                    "aux_exit": int(step_aux_exit_last),
                    "group_lrs": group_lrs,
                    "exit_losses": exit_l,
                    "sft_step_skipped": bool(sft_step_skipped),
                    "loop_margin_rank_loss": (
                        round(cached_margin_rank_raw, 4)
                        if loop_margin_rank_weight > 0.0
                        else None
                    ),
                    "margin_rank_loss": (
                        round(
                            cached_margin_rank_raw * loop_margin_rank_weight, 4
                        )
                        if loop_margin_rank_weight > 0.0
                        else None
                    ),
                    "kl_anchor_loss": (
                        round(kl_anchor_loss_metric, 4)
                        if kl_anchor_active
                        else None
                    ),
                    "kl_anchor_weight_effective": (
                        round(step_kl_anchor_weight_effective, 4)
                        if kl_anchor_active
                        else None
                    ),
                    "kl_anchor_grad_norm": (
                        round(step_kl_anchor_grad_norm, 6)
                        if kl_anchor_active
                        else None
                    ),
                }
                if pref_mode_s != "none":
                    rec["pref_mode"] = pref_mode_s
                    rec["pref_beta"] = pref_beta
                    rec["pref_ref_ckpt"] = pref_ref_ckpt_s
                if not pack_mode:
                    # P1-4: log the real-token accounting explicitly.
                    rec["real_tokens_seen"] = tokens_seen
                    rec["token_accounting"] = "real_non_pad"
                print(
                    f"[sft] step {step:6d}/{total_steps} | tok {tokens_seen:10,d}"
                    f"{' real' if not pack_mode else ''} | "
                    f"loss {loss_val:.4f} | lr {cur_lr:.2e} | {tok_s:,.0f} tok/s",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                t_log = time.perf_counter()
                tokens_since_log = 0

            if args.save_every > 0 and step % args.save_every == 0:
                if device_side_skip:
                    tokens_seen = tokens_seen_base + int(good_tokens_t.item())
                step_ckpt = out_dir / f"ckpt_step_{step}.pt"
                latest_ckpt = out_dir / "ckpt_latest.pt"
                save_checkpoint(
                    step_ckpt,
                    model,
                    optimizer,
                    cfg,
                    step,
                    tokens_seen,
                    None,
                    param_counts,
                    data_state=last_consumed_state,
                    scaler=scaler,
                    extra_meta=_extra_ckpt_meta(),
                )
                link_or_copy_checkpoint(step_ckpt, latest_ckpt)
                if args.backup_dir or args.backup_url:
                    backup_checkpoint(
                        latest_ckpt, backup_dir=args.backup_dir, backup_url=args.backup_url
                    )
                if not (keep_decay_ckpts and step >= decay_start_step):
                    rotate_step_checkpoints(out_dir, args.keep_last_ckpts)

        if device_side_skip:
            tokens_seen = tokens_seen_base + int(good_tokens_t.item())

        if ema_eval and ema_shadow is not None:
            # Clean EMA export path: swap the fp32 EMA shadow into model weights
            # before writing the final checkpoint (and any chat-smoke eval).
            raw_ema_model = unwrap_model(model)
            with torch.no_grad():
                for n, p in raw_ema_model.named_parameters():
                    if n in ema_shadow and p.requires_grad:
                        p.copy_(
                            ema_shadow[n].to(device=p.device, dtype=p.dtype)
                        )
            # P2: re-center output embeddings after EMA weight swap when use_oec=True.
            if bool(getattr(cfg, "use_oec", False)) and hasattr(
                raw_ema_model, "center_output_embeddings_"
            ):
                raw_ema_model.center_output_embeddings_()
            ema_applied_to_weights = True
            if args.fp8:
                refresh_fp8_weights(model)
            print(
                "[sft] EMA shadow swapped into live model weights for final "
                "checkpoint/eval (--ema-eval)",
                flush=True,
            )

        final_ckpt = out_dir / "ckpt_final.pt"
        # P1-6: write the final checkpoint on every clean exit that trained at
        # least one step (or when it is missing), saving the ACTUAL last trained
        # step (last_step), never the scheduled total_steps.
        if last_step > start_step or not final_ckpt.exists():
            save_checkpoint(
                final_ckpt,
                model,
                optimizer,
                cfg,
                last_step,
                tokens_seen,
                None,
                param_counts,
                data_state=prefetcher.state_dict(),
                scaler=scaler,
                backup_dir=args.backup_dir,
                backup_url=args.backup_url,
                extra_meta=_extra_ckpt_meta(),
            )
            link_or_copy_checkpoint(final_ckpt, out_dir / "ckpt_latest.pt")
    finally:
        prefetcher.close()

    smoke_summary: Optional[dict[str, Any]] = None
    if bool(getattr(args, "chat_smoke_eval", False)) and final_ckpt.exists():
        from eval_chat_smoke import run_chat_smoke_eval

        eval_model = unwrap_model(model)
        eval_model.eval()
        eng_eval = getattr(eval_model, "engram_table", None)
        has_freq_toggle = eng_eval is not None and hasattr(eng_eval, "set_freq_mask_active")
        prev_freq_active = bool(getattr(eng_eval, "_freq_mask_active", False)) if has_freq_toggle else False
        if has_freq_toggle:
            eng_eval.set_freq_mask_active(False)
        try:
            smoke_summary = run_chat_smoke_eval(
                eval_model,
                tokenizer,
                cfg,
                device=device,
                dtype=amp_dtype,
                out_md=out_dir / "chat_smoke.md",
                out_json=out_dir / "chat_smoke.json",
                loops=loop_min if cfg.is_looped else None,
            )
        finally:
            if has_freq_toggle:
                eng_eval.set_freq_mask_active(prev_freq_active)
        print(
            f"[sft-smoke] wrote {out_dir / 'chat_smoke.md'} "
            f"(prompts={smoke_summary['n_prompts']} slop={smoke_summary['n_slop']} "
            f"empty={smoke_summary['n_empty']})",
            flush=True,
        )

    result = {
        "final_checkpoint": str(final_ckpt),
        "steps": last_step,  # P1-6: actual trained steps, not the scheduled total
        "total_steps": total_steps,
        "tokens_seen": tokens_seen,
        "loss_history": loss_history,
    }
    if smoke_summary is not None:
        result["chat_smoke"] = smoke_summary
    return result


def main() -> None:
    args = parse_args()
    train_sft(args)


if __name__ == "__main__":
    main()
