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
        limit = min(e, s + 9)
        for p in range(s + 1, limit):
            if ids[p] in nl_probe:
                return p + 1 - s
        # No role-terminating newline nearby (synthetic encodings):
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
        if not ids:
            return None
        if len(ids) != len(mask):
            raise ValueError(f"Mismatched lengths: ids={len(ids)} vs mask={len(mask)}")
        if len(ids) > chunk_len:
            ids, mask = _truncate_sft_conversation(
                ids, mask, chunk_len, im_start_id,
                im_end_id=im_end_id, newline_ids=newline_ids, first_turn_role=first_role,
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
) -> tuple[list[int], list[bool]]:
    """Encode a ChatML conversation, raw MC completion replay, or raw pretraining replay record."""
    if not isinstance(record, dict):
        return [], []

    # Raw MC-format completion replay (no ChatML wrappers, supervises completion tokens only).
    if "raw_prompt" in record and "raw_completion" in record:
        prompt_ids = tokenizer.encode(_safe_str(record["raw_prompt"]), add_special_tokens=False)
        comp_ids = tokenizer.encode(_safe_str(record["raw_completion"]), add_special_tokens=False)
        if not comp_ids:
            return [], []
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
        return ids, [False] + [True] * (len(ids) - 1)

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
        rng = random.Random(seed)
        while True:
            idxs = list(range(len(records)))
            rng.shuffle(idxs)
            for i in idxs:
                yield records[i]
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
    ) -> None:
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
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
        }
        self._lock = threading.Lock()
        self._prefetch_q: Optional[queue.Queue] = None
        self._prefetch_stop: Optional[threading.Event] = None
        self._prefetch_thread: Optional[threading.Thread] = None
        self._prefetch_error: Optional[BaseException] = None
        self._reset_iter()
        if self.prefetch_batches > 0:
            self._start_prefetch()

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
                )
                if not ids:
                    continue
                # P1-5: thread the first turn's role so truncation can pin a
                # system turn 0 across a context gap (and never a non-system one).
                first_role = None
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
                yield ids, mask, first_role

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
        if self.prefetch_batches <= 0 or self._prefetch_thread is not None:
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
            t.join(timeout=5.0)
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
) -> int:
    """Stochastic aux_exit index for one micro-step, mirroring train.py (P1-3b).

    Exits below `cfg.r_min_sup` are NEVER supervised: choices are drawn from
    [r_min_sup, step_num_loops - 2] (n_aux_choices = step_num_loops - 1 - r_min_sup),
    and -1 (final-exit only) is returned when deep supervision is off, when no
    aux choice exists (n_aux_choices <= 0), or on non-sampling micro-steps.
    """
    if step_num_loops <= 1:
        return -1
    r_min_sup = max(0, int(getattr(cfg, "r_min_sup", 0)))
    n_aux_choices = step_num_loops - 1 - r_min_sup
    if deep_supervision == "stochastic" and n_aux_choices > 0:
        if global_micro % 4 == 0:
            return r_min_sup + ((global_micro // 4) % n_aux_choices)
        return -1
    return -1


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
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument(
        "--engram-dropout",
        type=float,
        default=0.0,
        help="Engram dropout override for SFT (default: 0.0)",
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
        choices=["none", "mlp", "every2", "full", "loop"],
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
    return args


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


def _safe_torch_load(path: Path | str, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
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


def _compile_sft_model(model: torch.nn.Module, args: argparse.Namespace):
    """Compile the SFT model, using dynamic shapes for the variable-length --no-pack path.

    With `--no-pack --pad-multiple 16`, dynamic padding plus `loops=4..8` produces
    dozens of distinct (seq_len, R) shapes. Passing `dynamic=True` lets Inductor
    compile symbolically (~1-2 graphs per loop count) instead of hitting the
    `cache_size_limit` recompile storm. CUDAGraph-backed modes (reduce-overhead /
    max-autotune) conflict with dynamic shapes, so they warn and keep static
    compilation instead of failing late in training.
    """
    pack = bool(getattr(args, "pack", False))
    compile_mode = str(getattr(args, "compile_mode", "default"))
    dynamic: Optional[bool] = None
    if not pack:
        if compile_mode in ("reduce-overhead", "max-autotune"):
            warnings.warn(
                f"train_sft: --no-pack with --compile-mode {compile_mode} uses CUDA graphs "
                "and conflicts with torch.compile(dynamic=True); falling back to static "
                "compilation. Use --compile-mode default (or max-autotune-no-cudagraphs) "
                "to enable dynamic shapes and avoid the multi-graph recompile storm.",
                UserWarning,
                stacklevel=2,
            )
        else:
            dynamic = True
    return torch.compile(model, mode=compile_mode, dynamic=dynamic)


def train_sft(
    args: argparse.Namespace,
    tokenizer=None,
    model_overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    set_seed(args.seed)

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
        _safe_torch_load(resume_path, map_location="cpu")
        if resume_path is not None
        else None
    )

    engram_dropout = float(getattr(args, "engram_dropout", 0.0))
    # Audit trail for iterative rounds (--ckpt handoffs): recorded into every
    # checkpoint this run writes so RFT/RL iterations stay traceable.
    init_from_meta: dict[str, Any] = {}
    # When --fp8 is on, weight loading is DEFERRED until after apply_fp8_training so
    # Float8Linear modules exist to receive the checkpoint entries (mirrors train.py).
    pending_state_dict: Optional[dict[str, Any]] = None
    if resume_payload is not None:
        cfg = ModelConfig.from_dict(resume_payload["config"])
        cfg.ce_chunk_size = args.ce_chunk_size
        cfg.ce_backend = args.ce_backend
        cfg.sdpa_backend = args.sdpa_backend
        cfg.use_fused_ops = not args.no_fused_ops
        cfg.engram_dropout = engram_dropout
        _resolve_fp8_ce(cfg, args)
        model = build_model(cfg, load_canon_from_tokenizer=False)
        if args.fp8:
            pending_state_dict = _strip_wrapper_prefixes(dict(resume_payload["model_state_dict"]))
        else:
            model.load_state_dict(
                _strip_wrapper_prefixes(dict(resume_payload["model_state_dict"])), strict=True
            )
    elif args.ckpt:
        ckpt_payload = _safe_torch_load(Path(args.ckpt), map_location="cpu")
        cfg = ModelConfig.from_dict(ckpt_payload["config"])
        cfg.ce_chunk_size = args.ce_chunk_size
        cfg.ce_backend = args.ce_backend
        cfg.sdpa_backend = args.sdpa_backend
        cfg.use_fused_ops = not args.no_fused_ops
        cfg.engram_dropout = engram_dropout
        _resolve_fp8_ce(cfg, args)
        model = build_model(cfg, load_canon_from_tokenizer=False)
        if args.fp8:
            pending_state_dict = _strip_wrapper_prefixes(dict(ckpt_payload["model_state_dict"]))
        else:
            model.load_state_dict(
                _strip_wrapper_prefixes(dict(ckpt_payload["model_state_dict"])), strict=True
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
            "engram_dropout": engram_dropout,
        }
        if args.small_engram_for_test:
            ov["engram_2gram_primes"] = (1009, 1013, 1019, 1021)
            ov["engram_3gram_primes"] = (2003, 2011, 2017, 2027)
        if model_overrides:
            ov.update(model_overrides)
        cfg = get_preset_config(args.variant, **ov)
        _resolve_fp8_ce(cfg, args)
        model = build_model(cfg, load_canon_from_tokenizer=False)

    if getattr(model, "engram_table", None) is not None:
        model.engram_table.dropout.p = engram_dropout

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
    if cfg.is_looped:
        prev_max_trained = (
            cfg.max_trained_loops if cfg.max_trained_loops > 0 else cfg.default_num_loops
        )
        if loop_max > prev_max_trained:
            # Warm-start newly unlocked loop conditioning slots from last trained slot
            # so Stage 3 doesn't inject untrained random noise vectors into a pretrained backbone.
            # Guard against v2 fourier_film models where loop_step_emb is None.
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
            if prev_max_trained >= 1:
                with torch.no_grad():
                    src_idx = prev_max_trained - 1
                    for slot in range(prev_max_trained, min(loop_max, cfg.max_loops)):
                        if (
                            loop_step_emb is not None
                            and src_idx < loop_step_emb.weight.shape[0]
                            and slot < loop_step_emb.weight.shape[0]
                        ):
                            loop_step_emb.weight[slot].copy_(loop_step_emb.weight[src_idx])
                        if (
                            loop_attn_scales is not None
                            and src_idx < loop_attn_scales.shape[0]
                            and slot < loop_attn_scales.shape[0]
                        ):
                            loop_attn_scales[slot].copy_(loop_attn_scales[src_idx])
                        if (
                            loop_ffn_scales is not None
                            and src_idx < loop_ffn_scales.shape[0]
                            and slot < loop_ffn_scales.shape[0]
                        ):
                            loop_ffn_scales[slot].copy_(loop_ffn_scales[src_idx])
                        if (
                            v_res_lambdas is not None
                            and src_idx < v_res_lambdas.shape[0]
                            and slot < v_res_lambdas.shape[0]
                        ):
                            v_res_lambdas[slot].copy_(v_res_lambdas[src_idx])
                        if (
                            loop_gate_bias is not None
                            and src_idx < loop_gate_bias.shape[0]
                            and slot < loop_gate_bias.shape[0]
                        ):
                            loop_gate_bias[slot].copy_(loop_gate_bias[src_idx])
                        if (
                            loop_gate_temp is not None
                            and src_idx < loop_gate_temp.shape[0]
                            and slot < loop_gate_temp.shape[0]
                        ):
                            loop_gate_temp[slot].copy_(loop_gate_temp[src_idx])
            # P1-13: clamp to cfg.max_loops. fourier_film configs may train with
            # loop_max > max_loops (resolve_loop_range allows it), but saving
            # max_trained_loops > max_loops makes the checkpoint fail ModelConfig
            # from_dict validation ("must be in [0, max_loops]") on reload.
            trained_loops = min(loop_max, int(cfg.max_loops))
            cfg.max_trained_loops = trained_loops
            model.cfg.max_trained_loops = trained_loops

    model.set_grad_checkpointing(ckpt_mode)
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
        model.load_state_dict(pending_state_dict, strict=True)
        pending_state_dict = None
        if args.fp8:
            # P0-2: loading weights invalidates cached FP8/MXFP8 quantizations.
            n_refreshed = refresh_fp8_weights(model)
            if n_refreshed:
                print(f"[sft-fp8] refreshed {n_refreshed} cached weight(s) after load_state_dict", flush=True)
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

    if args.engram_lr_mult == 0.0:
        engram_mod = getattr(model, "engram_table", None)
        if engram_mod is not None:
            for p in engram_mod.parameters():
                p.requires_grad_(False)

    optimizer = build_optimizer(
        model,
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
    )

    start_step = 0
    tokens_seen = 0
    if resume_payload is not None:
        saved_opt_sd = resume_payload.get("optimizer_state_dict")
        if saved_opt_sd is not None:
            opt_resume_status = load_optimizer_state_compat(
                optimizer,
                saved_opt_sd,
                unwrap_model(model),
                saved_model_sd=resume_payload.get("model_state_dict"),
            )
        else:
            opt_resume_status = "fresh (no optimizer_state_dict in checkpoint)"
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

    use_inductor_cudagraphs = (
        use_cuda
        and (not args.no_compile)
        and args.compile_mode in ("reduce-overhead", "max-autotune")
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

    if args.pack:
        warnings.warn(
            "train_sft --pack: sequence packing is enabled WITHOUT document-level attention "
            "masking (model.py applies full causal attention across the whole block), so "
            "tokens of one document attend to previous documents packed into the same "
            "block (cross-document contamination). The default --no-pack yields isolated "
            "per-sample padded batches.",
            RuntimeWarning,
            stacklevel=2,
        )
        print(
            "[sft-warn] --pack enabled without doc masking: cross-document attention "
            "contamination is possible (default is --no-pack)",
            flush=True,
        )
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
        pack=bool(getattr(args, "pack", False)),
        pad_multiple=int(getattr(args, "pad_multiple", 64)),
        bucket_window_mult=int(getattr(args, "bucket_window_mult", 8)),
    )
    if resume_payload is not None and "data_state" in resume_payload:
        stream.load_state_dict(resume_payload["data_state"])
    prefetcher = CUDAStreamPrefetcher(stream, device=device, enabled=use_cuda)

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
    pack_mode = bool(getattr(args, "pack", False))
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

    # Real-token accounting base (resume offset) for no-pack mode. Capture
    # BEFORE the probe pulls below so the probed batches count toward the first steps.
    real_counter_start = _consumed_real_tokens()
    real_base = (tokens_seen - real_counter_start) if not pack_mode else 0
    real_at_last_log = _consumed_real_tokens()
    # With --no-pack, right-padding must not count against --max-tokens.
    # Probe up to 4 steps of micro-batches up front to measure actual real tokens/step
    # (accounting for dynamic padding shrinkage and bucket variance), and reuse each
    # probed batch along with its exact prefetcher state snapshot.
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
        max_probe_steps = 4
        probe_steps_done = 0
        real_before = _read_real_tokens_from_state(prefetcher.state_dict())
        probe_real_after = real_before
        for _ in range(max_probe_steps):
            for _ in range(args.grad_accum):
                mb_probe = prefetcher.next_batch()
                st_probe = prefetcher.state_dict()
                pre_pulled.append((mb_probe, st_probe))
                probe_real_after = _read_real_tokens_from_state(st_probe)
            probe_steps_done += 1
            if (probe_real_after - real_before) >= args.max_tokens:
                break
        real_probe = probe_real_after - real_before
        padded_probe = sum(int(x.numel()) for (x, _), _ in pre_pulled)
        if padded_probe > 0:
            real_ratio = real_probe / float(padded_probe)
        if probe_steps_done > 0 and real_probe > 0:
            probe_real_per_step = real_probe / float(probe_steps_done)
        print(
            f"[sft] no-pack real-token probe: {real_probe}/{padded_probe} "
            f"(ratio={real_ratio:.3f}, real_per_step={probe_real_per_step or 0.0:.1f}) "
            f"over {probe_steps_done} probed step(s)",
            flush=True,
        )
    budget_tokens_per_step = (
        tokens_per_step
        if pack_mode
        else (
            max(1, int(round(probe_real_per_step)))
            if probe_real_per_step is not None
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
    warmup_steps = int(total_steps * args.warmup_frac)
    decay_steps = int(total_steps * args.decay_frac)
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
        decay_start_step = max(1, total_steps - decay_steps) if args.lr_schedule == "wsd" else total_steps + 1

        for step in range(start_step + 1, hard_cap_steps + 1):
            # P1-4: in no-pack budget mode, stop as soon as the REAL token budget
            # is delivered. The check runs EVERY step (not only past the scheduled
            # steps): the 1-step probe can misestimate the real/padded ratio when
            # batch lengths vary, and gating the check on step > total_steps let
            # training overshoot --max-tokens by a full schedule. Checking every
            # step stops within one step of the requested real-token budget.
            if budget_from_real_tokens:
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
            lr_mult = get_lr_multiplier(
                args.lr_schedule,
                step - 1,
                total_steps,
                warmup_steps,
                decay_steps,
                args.min_lr_ratio,
                wsd_decay_shape=wsd_decay_shape,
            )
            for group in optimizer.param_groups:
                group["lr"] = float(group.get("base_lr", args.lr)) * lr_mult

            optimizer.zero_grad(set_to_none=not sft_keep_grads)
            accum_loss = torch.zeros((), dtype=torch.float32, device=device)
            if cfg.is_looped:
                step_num_loops: Optional[int] = _sample_step_loops(
                    loop_min, loop_max, step, total_steps, schedule=loop_schedule
                )
            else:
                step_num_loops = None

            # Prefetch all grad_accum micro-batches for this step so we can compute exact
            # token-level loss normalization across variable-length assistant responses.
            # P1-4: the probed batches are reused as the first step's micro-batches.
            micro_batches = []
            while pre_pulled and len(micro_batches) < args.grad_accum:
                mb_item, st_item = pre_pulled.pop(0)
                micro_batches.append(mb_item)
                last_consumed_state = st_item
            while len(micro_batches) < args.grad_accum:
                micro_batches.append(prefetcher.next_batch())
                last_consumed_state = prefetcher.state_dict()
            micro_valid_counts = [
                (y_mb != -100).sum().to(torch.float32) for _, y_mb in micro_batches
            ]
            step_valid_total = torch.stack(micro_valid_counts).sum().clamp(min=1.0)

            for micro_idx, ((x, y), n_valid_mb) in enumerate(zip(micro_batches, micro_valid_counts)):
                if cfg.is_looped:
                    assert step_num_loops is not None
                    global_micro = (step - 1) * args.grad_accum + micro_idx
                    aux_exit_idx = _sample_aux_exit_index(
                        cfg,
                        str(args.deep_supervision),
                        int(step_num_loops),
                        global_micro,
                    )
                    aux_exit_arg: int | torch.Tensor = (
                        aux_exit_tensors[aux_exit_idx] if aux_exit_idx >= 0 else -1
                    )
                else:
                    aux_exit_arg = -1

                if use_inductor_cudagraphs:
                    torch.compiler.cudagraph_mark_step_begin()

                mb_weight = n_valid_mb / step_valid_total
                with autocast_ctx():
                    if cfg.is_looped:
                        out = model(
                            x,
                            targets=y,
                            num_loops=step_num_loops,
                            deep_supervision=args.deep_supervision,
                            aux_exit=aux_exit_arg,
                        )
                    else:
                        out = model(x, targets=y)
                    loss = out.loss * mb_weight

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                accum_loss.add_(out.loss.detach().float() * mb_weight)

            is_log_step = (
                step % args.log_every == 0
                or step == start_step + 1
                or step == total_steps
                or step == hard_cap_steps
            )

            # Device-side finiteness guard: compute the skip flag on device and
            # forward it to optimizers that accept found_inf (MuonAdamW) with zero
            # D2H sync. For plain AdamW without found_inf, fuse the host check with
            # loss readout on log steps and mask non-finite grads on-device on non-log
            # steps so non-log steps never stall the GPU pipeline.
            step_nonfinite: Optional[torch.Tensor] = None
            total_norm: Optional[torch.Tensor] = None
            if args.grad_clip > 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if not scaler.is_enabled():
                    step_nonfinite = ~torch.isfinite(total_norm)
            elif not scaler.is_enabled():
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if grads:
                    total_norm = torch.linalg.vector_norm(
                        torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in grads])
                    )
                    step_nonfinite = ~torch.isfinite(total_norm)

            cached_loss_val: Optional[float] = None
            sft_step_skipped = False
            if step_nonfinite is not None and _step_takes_found_inf:
                # Device-side skip: the optimizer no-ops internally on found_inf=1.
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step(found_inf=step_nonfinite)
                raw_model = unwrap_model(model)
                if getattr(raw_model, "quad_c_det", None) is not None:
                    raw_model.project_quad_c_det_(
                        skip=None if scaler.is_enabled() else step_nonfinite
                    )
            elif step_nonfinite is not None and not scaler.is_enabled():
                if is_log_step and total_norm is not None:
                    loss_v, gn_v = torch.stack(
                        (accum_loss, total_norm.detach().float())
                    ).tolist()
                    cached_loss_val = float(loss_v)
                    if not math.isfinite(float(gn_v)):
                        print(
                            f"[sft-warn] step={step} non-finite grad_norm; skipping step",
                            flush=True,
                        )
                        optimizer.zero_grad(set_to_none=not sft_keep_grads)
                        sft_step_skipped = True
                    else:
                        optimizer.step()
                        raw_model = unwrap_model(model)
                        if getattr(raw_model, "quad_c_det", None) is not None:
                            raw_model.project_quad_c_det_()
                else:
                    # Non-log step: zero any non-finite gradients on-device (zero D2H sync)
                    # so NaN/Inf never reaches optimizer.step().
                    for p in model.parameters():
                        if p.grad is None:
                            continue
                        if p.grad.is_sparse:
                            p.grad = p.grad.coalesce()
                            p.grad.values().masked_fill_(step_nonfinite, 0.0)
                        else:
                            p.grad.masked_fill_(step_nonfinite, 0.0)
                    optimizer.step()
                    raw_model = unwrap_model(model)
                    if getattr(raw_model, "quad_c_det", None) is not None:
                        raw_model.project_quad_c_det_()
            else:
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                # Quad-RBF guardrail: project the raw quad_c_det parameter back
                # into the gradient-live open interval after every optimizer step.
                raw_model = unwrap_model(model)
                if getattr(raw_model, "quad_c_det", None) is not None:
                    raw_model.project_quad_c_det_(
                        skip=None if scaler.is_enabled() else step_nonfinite
                    )

            # P0-2: refresh cached FP8/MXFP8 weights after every non-skipped
            # optimizer step (host-observed skips excluded; device-side
            # found_inf/scaler skips re-quantize unchanged weights, idempotent).
            if args.fp8 and not sft_step_skipped:
                refresh_fp8_weights(model)

            if pack_mode:
                tokens_seen += tokens_per_step
                tokens_since_log += tokens_per_step
            else:
                # Count REAL (non-pad) tokens CONSUMED (cursor snapshot,
                # immune to producer-ahead prefetch races).
                tokens_seen = real_base + _consumed_real_tokens()
                tokens_since_log = _consumed_real_tokens() - real_at_last_log

            if is_log_step:
                loss_val = (
                    cached_loss_val if cached_loss_val is not None else float(accum_loss.item())
                )
                loss_history.append(loss_val)
                dt = max(1e-6, time.perf_counter() - t_log)
                tok_s = tokens_since_log / dt
                cur_lr = optimizer.param_groups[0]["lr"]
                rec = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "sft_loss": round(loss_val, 4),
                    "num_loops": step_num_loops if step_num_loops is not None else 1,
                    "lr": cur_lr,
                    "tok_s": round(tok_s, 1),
                }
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
                if not pack_mode:
                    real_at_last_log = _consumed_real_tokens()

            if args.save_every > 0 and step % args.save_every == 0:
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
                    extra_meta={
                        "loop_range": {"min": loop_min, "max": loop_max},
                        "total_steps": total_steps,  # P1-6: LR continuity on resume
                        "max_tokens": int(args.max_tokens or 0),  # P2 round 5: budget-change detection
                        **sft_fp8_meta,
                        **({"stage": args.stage_tag} if getattr(args, "stage_tag", "") else {}),
                        **({"init_from": init_from_meta} if init_from_meta else {}),
                    },
                )
                link_or_copy_checkpoint(step_ckpt, latest_ckpt)
                if args.backup_dir or args.backup_url:
                    backup_checkpoint(
                        latest_ckpt, backup_dir=args.backup_dir, backup_url=args.backup_url
                    )
                if not (keep_decay_ckpts and step >= decay_start_step):
                    rotate_step_checkpoints(out_dir, args.keep_last_ckpts)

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
                extra_meta={
                    "loop_range": {"min": loop_min, "max": loop_max},
                    "total_steps": total_steps,
                    "max_tokens": int(args.max_tokens or 0),
                    **sft_fp8_meta,
                    **({"stage": args.stage_tag} if getattr(args, "stage_tag", "") else {}),
                    **({"init_from": init_from_meta} if init_from_meta else {}),
                },
            )
            link_or_copy_checkpoint(final_ckpt, out_dir / "ckpt_latest.pt")
    finally:
        prefetcher.close()

    smoke_summary: Optional[dict[str, Any]] = None
    if bool(getattr(args, "chat_smoke_eval", False)) and final_ckpt.exists():
        from eval_chat_smoke import run_chat_smoke_eval

        eval_model = unwrap_model(model)
        eval_model.eval()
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
