"""WT-P2D (`stage4-grpo-v5`) CPU unit, parity, and mutant tests for `train_grpo.py`.

Covers every WT-P2D item from `/root/.local/share/seimei/v5-posttrain-infer-plan.md`:
  - P0-03: `normed_h` kwarg guard on shortlist & non-shortlist models / legacy mocks
  - P0-05: `tail_loop` CLI, `--ckpt-trigger-r`, `--ckpt-from-loop`, `--no-fp8`,
           signature-safe forwarding, and B-6 LC-MoA guard (`from_loop <= 3`, fallback `2`)
  - P0-13: fail-closed `--resume` on `weights_only_checkpoint` or missing/invalid
           `optimizer_state_dict`
  - P0-14: `--engram-uni-lr-mult` resolution, selective `engram_uni.weight` freeze,
           and signature-safe `build_optimizer` forwarding
  - P1-03: strict `has_shortlist` gating of `n_comp`/`n_flat`/`n_pol`/`n_ref`
           (no slice/cat/device-copy when `use_tiered_quad_head=False`)
  - P1-14: single-call `fused_linear_logprob` dispatch on full `total_c` (mock call
           count + forward/backward/entropy parity + `"auto"` default semantics)
  - P1-15: `build_frozen_ref_model` before `apply_fp8_training` + inter-epoch
           `refresh_fp8_weights` & `project_quad_c_det_` (including skipped-step mutant)
  - P2:    single-pass `logsumexp` in `_sample_next_token`, `--engram-lazy-lion`
           CLI + forwarding, and defensive `loop_mtp_proj.weight` stripping on load
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import reasoning_tasks as rt
import train_grpo
from config import ModelConfig, get_preset_config
from model import ModelOutput, QUAD_C_DET_PROJ_MAX, QUAD_C_DET_PROJ_MIN, build_model


# ---------------------------------------------------------------------------
# Tiny deterministic helpers
# ---------------------------------------------------------------------------


class _TinyTokenizer:
    vocab_size = 64
    eos_token_id = 3
    pad_token_id = 0

    def __init__(self) -> None:
        self._special = {"<|im_end|>": 3, "<|endoftext|>": 0, "<|im_start|>": 2}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return [2]
        return [4 + (ord(ch) % 50) for ch in text[:24]]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "#### 4"


def _tiny_v5_overrides(**extra: Any) -> dict[str, Any]:
    ov: dict[str, Any] = {
        "vocab_size": 64,
        "dim": 32,
        "d_emb": 16,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 64,
        "n_prelude_layers": 1,
        "n_core_layers": 2,
        "n_coda_layers": 1,
        "max_loops": 4,
        "default_num_loops": 2,
        "max_trained_loops": 2,
        "max_seq_len": 128,
        "use_engram": False,
        "engram_d_head": 4,
        "engram_d_uni": 8,
        "engram_2gram_primes": (31, 37),
        "engram_3gram_primes": (41, 43),
        "engram_dropout": 0.0,
        "use_fused_ops": False,
        "use_triton_attn": False,
        "sdpa_backend": "math",
        "ce_backend": "chunked",
        "ce_chunk_size": 32,
        "use_spelling_bee": False,
        "use_tiered_quad_head": False,
        "dispersion_loss_weight": 0.0,
        "loop_mtp_weight": 0.0,
    }
    ov.update(extra)
    return ov


def _tiny_v5_model(**extra: Any) -> tuple[nn.Module, ModelConfig]:
    cfg = get_preset_config("looped_engram_50m_v5", **_tiny_v5_overrides(**extra))
    model = build_model(cfg, load_canon_from_tokenizer=False)
    return model, cfg


def _save_ckpt(path: Path, model: nn.Module, cfg: ModelConfig, **extra: Any) -> None:
    payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "step": 1,
        "tokens_seen": 100,
    }
    payload.update(extra)
    torch.save(payload, path)


def _rb(total: float, *, correct: bool = False) -> rt.RewardBreakdown:
    return rt.RewardBreakdown(
        total=float(total),
        correct=bool(correct),
        correct_reward=(1.0 if correct else 0.0),
        format_ok=(total > 0.0),
        format_reward=(0.15 if total > 0.0 else 0.0),
        length_penalty=0.0,
        loop_detected=False,
        unclosed_think=False,
        loop_penalty=0.0,
        pred=("4" if correct else "0"),
        think_tokens=0,
        total_tokens=4,
        partial_credit=0.0,
    )


# ---------------------------------------------------------------------------
# 1. P0-03: normed_h kwarg guard on shortlist & non-shortlist models / mocks
# ---------------------------------------------------------------------------


class _LegacyMockNoNormedH(nn.Module):
    """Minimal mock whose `_project_logits_from_emb(h, q=None)` rejects `normed_h`."""

    def __init__(self, vocab_size: int = 64, d_emb: int = 16, emit_normed: bool = False) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_emb)
        self.proj = nn.Linear(d_emb, d_emb, bias=False)
        self.emit_normed = emit_normed
        self.project_calls = 0

    def _project_logits_from_emb(
        self, h_emb: torch.Tensor, q_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        self.project_calls += 1
        return F.linear(h_emb, self.tok_emb.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values=None,
        use_cache: bool = False,
        return_logits: bool = True,
        return_final_hidden: bool = False,
        num_loops: Optional[int] = None,
    ) -> ModelOutput:
        h = self.proj(self.tok_emb(input_ids))
        logits = self._project_logits_from_emb(h) if return_logits else None
        normed = h.clone() if (return_final_hidden and self.emit_normed) else None
        if use_cache and past_key_values is not None:
            # Minimal cache mock supporting expand_batch for prefix_share_prefill.
            class _FakeCache:
                def expand_batch(self, bsz: int):
                    return self

            past_key_values = _FakeCache()
        return ModelOutput(
            logits=logits,
            past_key_values=past_key_values,
            final_hidden=h if return_final_hidden else None,
            final_normed_hidden=normed,
        )


def test_p0_03_normed_h_guard_on_legacy_mock_all_four_sites():
    """Legacy mocks without `normed_h` parameter must never raise TypeError at any site."""
    torch.manual_seed(0)
    tok = _TinyTokenizer()
    for emit_normed in (False, True):
        mock = _LegacyMockNoNormedH(emit_normed=emit_normed)
        ref_mock = _LegacyMockNoNormedH(emit_normed=emit_normed)
        mock.eval()
        ref_mock.eval()

        # Site 1: generate_rollouts_batch with prefix_share_prefill=True (:1671)
        out_ps = train_grpo.generate_rollouts_batch(
            mock,
            tok,
            [[2, 5, 6], [2, 5, 6]],
            max_new_tokens=2,
            max_seq_len=32,
            temperature=0.0,
            cudagraph_decode=False,
            prefix_share_prefill=True,
        )
        assert len(out_ps) == 2 and all(len(c) >= 1 for c in out_ps)

        # Site 2: generate_rollouts_batch eager prefill (:1730)
        out_eager = train_grpo.generate_rollouts_batch(
            mock,
            tok,
            [[2, 5, 6]],
            max_new_tokens=2,
            max_seq_len=32,
            temperature=0.0,
            cudagraph_decode=False,
            prefix_share_prefill=False,
        )
        assert len(out_eager) == 1 and len(out_eager[0]) >= 1

        # Site 3: compute_completion_logprobs & batch (:2097)
        lp1 = train_grpo.compute_completion_logprobs(
            mock, [2, 5, 6], [7, 8, 9], logprob_chunk_size=2, use_fused_logprob="off"
        )
        lp_b = train_grpo.compute_completion_logprobs_batch(
            mock,
            [[2, 5, 6], [2, 9]],
            [[7, 8, 9], [10, 11]],
            logprob_chunk_size=2,
            use_fused_logprob="off",
        )
        assert lp1.shape == (3,)
        assert len(lp_b) == 2 and torch.allclose(lp_b[0], lp1, atol=1e-5)

        # Site 4: _project_chat_anchor_logits & _compute_chat_anchor_forward_kl_items (:3681)
        kl_items = train_grpo._compute_chat_anchor_forward_kl_items(
            mock,
            ref_mock,
            [([2, 5, 6], [7, 8, 9])],
            num_loops=None,
            device=torch.device("cpu"),
            ref_device=torch.device("cpu"),
            autocast_ctx=train_grpo.nullcontext,
            ref_autocast_ctx=train_grpo.nullcontext,
            logprob_chunk_size=2,
            temperature=1.0,
        )
        assert len(kl_items) == 1 and kl_items[0] is not None and kl_items[0].shape == (3,)
        assert mock.project_calls > 0


def test_p0_03_shortlist_model_forwards_normed_h_and_matches_full_logits():
    """TieredQuadHead (`head_shortlist`) models must forward `normed_h` and match full logits."""
    torch.manual_seed(7)
    model, _ = _tiny_v5_model(
        use_tiered_quad_head=True,
        tiered_quad_k=16,
    )
    assert getattr(model, "head_shortlist", None) is not None
    # Make shortlist contribution clearly non-zero so dropping normed_h would fail loudly.
    with torch.no_grad():
        model.head_shortlist.weight.fill_(0.5)
    model.eval()

    prompt = [2, 5, 6, 7]
    comp = [8, 9, 10, 11]
    x = torch.tensor((prompt + comp)[:-1], dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        full_logits = model(x, num_loops=2).logits[0, len(prompt) - 1 :, :].float()
        y = torch.tensor(comp, dtype=torch.long)
        ref_lp = full_logits.gather(-1, y.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(
            full_logits, dim=-1
        )
        # Verify shortlist actually changed the logits (non-vacuous test).
        out_h = model(x, num_loops=2, return_logits=False, return_final_hidden=True)
        h_c = out_h.final_hidden[0, len(prompt) - 1 :, :]
        q_c = out_h.final_quad_hidden[0, len(prompt) - 1 :, :]
        no_short_logits = model._project_logits_from_emb(h_c, q_c).float()
        assert (full_logits - no_short_logits).abs().max().item() > 0.1

        lp_single = train_grpo.compute_completion_logprobs(
            model, prompt, comp, num_loops=2, logprob_chunk_size=2, use_fused_logprob="on"
        )
        lp_batch = train_grpo.compute_completion_logprobs_batch(
            model, [prompt], [comp], num_loops=2, logprob_chunk_size=2, use_fused_logprob="on"
        )[0]
        kl_self = train_grpo._compute_chat_anchor_forward_kl_items(
            model,
            model,
            [(prompt, comp)],
            num_loops=2,
            device=torch.device("cpu"),
            ref_device=torch.device("cpu"),
            autocast_ctx=train_grpo.nullcontext,
            ref_autocast_ctx=train_grpo.nullcontext,
            logprob_chunk_size=2,
            temperature=1.0,
        )[0]

    assert torch.allclose(lp_single, ref_lp, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lp_batch, ref_lp, atol=1e-5, rtol=1e-5)
    assert kl_self is not None and torch.allclose(kl_self, torch.zeros_like(kl_self), atol=1e-5)

    # Mutant: missing final_normed_hidden on a shortlist model must fail loudly.
    orig_fwd = model.forward

    def _drop_normed(
        input_ids,
        *,
        return_logits: bool = True,
        return_final_hidden: bool = False,
        num_loops: Optional[int] = None,
        **kw,
    ):
        out = orig_fwd(
            input_ids,
            return_logits=return_logits,
            return_final_hidden=return_final_hidden,
            num_loops=num_loops,
            **kw,
        )
        out.final_normed_hidden = None
        return out

    model.forward = _drop_normed  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="final_normed_hidden"):
        train_grpo.compute_completion_logprobs(model, prompt, comp, num_loops=2)


# ---------------------------------------------------------------------------
# 2. P0-05: tail_loop CLI, --ckpt-trigger-r, --ckpt-from-loop, --no-fp8, B-6 LC-MoA
# ---------------------------------------------------------------------------


def test_p0_05_tail_loop_cli_no_fp8_and_lc_moa_guard():
    a = train_grpo.parse_args([])
    assert a.grad_checkpoint_mode == "none"
    assert a.ckpt_trigger_r == 4
    assert a.ckpt_from_loop == 3
    assert a.fp8 is False

    assert train_grpo.parse_args(["--grad-checkpoint-mode", "tail_loop"]).grad_checkpoint_mode == "tail_loop"
    assert train_grpo.parse_args(["--ckpt-mode", "tail_loop"]).grad_checkpoint_mode == "tail_loop"
    a_tl = train_grpo.parse_args(
        ["--grad-checkpoint-mode", "tail_loop", "--ckpt-trigger-r", "6", "--ckpt-from-loop", "2"]
    )
    assert a_tl.ckpt_trigger_r == 6 and a_tl.ckpt_from_loop == 2

    # --fp8 / --no-fp8 precedence (must never flip default to True!)
    assert train_grpo.parse_args(["--fp8"]).fp8 is True
    assert train_grpo.parse_args(["--no-fp8"]).fp8 is False
    assert train_grpo.parse_args(["--fp8", "--no-fp8"]).fp8 is False
    assert train_grpo.parse_args(["--no-fp8", "--fp8"]).fp8 is True

    with pytest.raises(SystemExit):
        train_grpo.parse_args(["--ckpt-trigger-r", "0"])
    with pytest.raises(SystemExit):
        train_grpo.parse_args(["--ckpt-from-loop", "-1"])

    # Integrated Wave-4 real model natively supports "tail_loop" (no fallback warning).
    real_m, cfg_real = _tiny_v5_model(use_lc_moa=False)
    eff_mode, trig_r, frm = train_grpo._configure_grad_checkpointing(
        real_m, cfg_real, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=3
    )
    assert eff_mode == "tail_loop"
    assert real_m.grad_checkpoint_mode == "tail_loop"
    assert (trig_r, frm) == (4, 3)

    # Legacy pre-Wave-4 model without "tail_loop" in VALID_CKPT_MODES still falls back to "loop".
    class _LegacyModel(nn.Module):
        VALID_CKPT_MODES = ("none", "powlu", "mlp", "every2", "full", "loop")

        def __init__(self) -> None:
            super().__init__()
            self.grad_checkpoint_mode = "none"

        def set_grad_checkpointing(
            self, enabled: bool | str, *, trigger_r: int = 4, from_loop: int = 3
        ) -> None:
            self.grad_checkpoint_mode = str(enabled)

    legacy_m = _LegacyModel()
    with pytest.warns(RuntimeWarning, match="tail_loop"):
        eff_mode, _, _ = train_grpo._configure_grad_checkpointing(
            legacy_m, cfg_real, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=3
        )
    assert eff_mode == "loop"
    assert legacy_m.grad_checkpoint_mode == "loop"

    # Wave-4-compatible model accepting tail_loop + trigger_r + from_loop:
    class _Wave4Model(nn.Module):
        VALID_CKPT_MODES = ("none", "powlu", "mlp", "every2", "full", "loop", "tail_loop")

        def __init__(self, use_lc_moa: bool = False) -> None:
            super().__init__()
            self.use_lc_moa = use_lc_moa
            self.calls: list[tuple[str, int, int]] = []

        def set_grad_checkpointing(
            self, enabled: bool | str, *, trigger_r: int = 4, from_loop: int = 3
        ) -> None:
            self.calls.append((str(enabled), int(trigger_r), int(from_loop)))

    cfg_non_moa = get_preset_config("looped_engram_50m_v5", **_tiny_v5_overrides(use_lc_moa=False))
    m_plain = _Wave4Model(use_lc_moa=False)
    eff = train_grpo._configure_grad_checkpointing(
        m_plain, cfg_non_moa, "tail_loop", ckpt_trigger_r=5, ckpt_from_loop=4
    )
    assert eff == ("tail_loop", 5, 4)
    assert m_plain.calls == [("tail_loop", 5, 4)]

    # B-6 LC-MoA guard: from_loop <= 3 allowed; from_loop > 3 warns and falls back to 2.
    cfg_moa = get_preset_config("looped_engram_50m_v5", **_tiny_v5_overrides(use_lc_moa=True))
    m_moa = _Wave4Model(use_lc_moa=True)
    eff_ok = train_grpo._configure_grad_checkpointing(
        m_moa, cfg_moa, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=3
    )
    assert eff_ok == ("tail_loop", 4, 3)
    assert m_moa.calls[-1] == ("tail_loop", 4, 3)

    with pytest.warns(RuntimeWarning, match="LC-MoA"):
        eff_clamped = train_grpo._configure_grad_checkpointing(
            m_moa, cfg_moa, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=4
        )
    assert eff_clamped == ("tail_loop", 4, 2)
    assert m_moa.calls[-1] == ("tail_loop", 4, 2)


# ---------------------------------------------------------------------------
# 3. P0-13: weights_only_checkpoint / missing optimizer_state_dict fail-closed resume
# ---------------------------------------------------------------------------


def test_p0_13_resume_fails_closed_on_weights_only_and_missing_opt_state(
    tmp_path: Path, monkeypatch
):
    torch.manual_seed(0)
    model, cfg = _tiny_v5_model()
    init_ckpt = tmp_path / "init.pt"
    _save_ckpt(init_ckpt, model, cfg)

    tok = _TinyTokenizer()
    counter = {"n": 0}

    def _fake_score(*a, **kw):
        counter["n"] += 1
        ok = (counter["n"] % 2) == 0
        return _rb(1.15 if ok else 0.15, correct=ok)

    monkeypatch.setattr(train_grpo, "score_grpo_response", _fake_score)

    out_dir = tmp_path / "grpo_run"
    base = [
        "--ckpt", str(init_ckpt),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-fused-ops",
        "--max-new-tokens", "4",
        "--max-seq-len", "64",
        "--prompts-per-step", "1",
        "--group-size", "2",
        "--rollout-batch-size", "2",
        "--min-loops", "2",
        "--max-loops", "2",
        "--kl-coef", "0.0",
        "--no-mask-overlong",
        "--log-every", "1",
        "--eval-every", "0",
        "--save-every", "1",
        "--lr", "1e-4",
    ]
    train_grpo.train_grpo(train_grpo.parse_args(base + ["--max-steps", "1"]), tokenizer=tok)
    latest = out_dir / "ckpt_latest.pt"
    orig_payload = torch.load(latest, map_location="cpu", weights_only=False)
    assert isinstance(orig_payload.get("optimizer_state_dict"), dict)

    # Case 1: weights_only_checkpoint=True (even with optimizer_state_dict present).
    wo_ckpt = tmp_path / "weights_only.pt"
    wo_payload = dict(orig_payload)
    wo_payload["weights_only_checkpoint"] = True
    torch.save(wo_payload, wo_ckpt)
    with pytest.raises(ValueError, match="weights-only"):
        train_grpo.train_grpo(
            train_grpo.parse_args(base + ["--max-steps", "2", "--resume", str(wo_ckpt)]),
            tokenizer=tok,
        )

    # Case 2: optimizer_state_dict missing / None.
    no_opt_ckpt = tmp_path / "no_opt.pt"
    no_opt_payload = dict(orig_payload)
    no_opt_payload["optimizer_state_dict"] = None
    torch.save(no_opt_payload, no_opt_ckpt)
    with pytest.raises(ValueError, match="optimizer_state_dict"):
        train_grpo.train_grpo(
            train_grpo.parse_args(base + ["--max-steps", "2", "--resume", str(no_opt_ckpt)]),
            tokenizer=tok,
        )

    # Case 3: optimizer_state_dict non-dict garbage.
    bad_opt_ckpt = tmp_path / "bad_opt.pt"
    bad_opt_payload = dict(orig_payload)
    bad_opt_payload["optimizer_state_dict"] = "corrupted"
    torch.save(bad_opt_payload, bad_opt_ckpt)
    with pytest.raises(ValueError, match="optimizer_state_dict"):
        train_grpo.train_grpo(
            train_grpo.parse_args(base + ["--max-steps", "2", "--resume", str(bad_opt_ckpt)]),
            tokenizer=tok,
        )

    # Case 4: valid checkpoint still resumes cleanly.
    res = train_grpo.train_grpo(
        train_grpo.parse_args(base + ["--max-steps", "2", "--resume", str(latest)]),
        tokenizer=tok,
    )
    assert res["steps"] == 2


# ---------------------------------------------------------------------------
# 4. P0-14 + P2: --engram-uni-lr-mult & --engram-lazy-lion
# ---------------------------------------------------------------------------


def test_p0_14_engram_uni_lr_mult_resolution_freeze_and_forwarding(tmp_path: Path, monkeypatch):
    # CLI defaults and validation
    a0 = train_grpo.parse_args([])
    assert a0.engram_lr_mult == 0.0
    assert a0.engram_uni_lr_mult is None
    assert a0.engram_lazy_lion is False
    assert train_grpo.parse_args(["--engram-uni-lr-mult", "0.25"]).engram_uni_lr_mult == pytest.approx(0.25)
    assert train_grpo.parse_args(["--engram-lazy-lion"]).engram_lazy_lion is True
    with pytest.raises(ValueError, match="engram-uni-lr-mult"):
        train_grpo.parse_args(["--engram-uni-lr-mult", "-0.1"])

    # Resolution truth table
    assert train_grpo._resolve_engram_uni_lr_mult(0.0, None) == 0.0
    assert train_grpo._resolve_engram_uni_lr_mult(0.05, None) == pytest.approx(0.05)
    assert train_grpo._resolve_engram_uni_lr_mult(1.0, None) == pytest.approx(1.0)
    assert train_grpo._resolve_engram_uni_lr_mult(5.0, None) == pytest.approx(1.0)
    assert train_grpo._resolve_engram_uni_lr_mult(0.0, 0.25) == pytest.approx(0.25)
    assert train_grpo._resolve_engram_uni_lr_mult(0.5, 0.0) == 0.0

    # Selective freezing on a real EngramTableV4 model
    def _engram_model() -> nn.Module:
        m, _ = _tiny_v5_model(
            use_engram=True,
            engram_2gram_primes=(101, 103, 107, 109),
            engram_3gram_primes=(127, 131, 137, 139),
        )
        return m

    # (a) Default --engram-lr-mult 0.0, --engram-uni-lr-mult None -> BOTH frozen
    m1 = _engram_model()
    eff1 = train_grpo._apply_engram_table_freeze(m1, 0.0, None)
    assert eff1 == 0.0
    assert m1.engram_table.engram_hash.weight.requires_grad is False
    assert m1.engram_table.engram_uni.weight.requires_grad is False

    # (b) --engram-lr-mult 0.0, --engram-uni-lr-mult 0.25 -> hash frozen, uni trainable
    m2 = _engram_model()
    eff2 = train_grpo._apply_engram_table_freeze(m2, 0.0, 0.25)
    assert eff2 == pytest.approx(0.25)
    assert m2.engram_table.engram_hash.weight.requires_grad is False
    assert m2.engram_table.engram_uni.weight.requires_grad is True

    # (c) --engram-lr-mult 0.1, --engram-uni-lr-mult 0.0 -> hash trainable, uni frozen
    m3 = _engram_model()
    eff3 = train_grpo._apply_engram_table_freeze(m3, 0.1, 0.0)
    assert eff3 == 0.0
    assert m3.engram_table.engram_hash.weight.requires_grad is True
    assert m3.engram_table.engram_uni.weight.requires_grad is False

    # (d) --engram-lr-mult 0.05, --engram-uni-lr-mult None -> BOTH trainable, eff=0.05
    m4 = _engram_model()
    eff4 = train_grpo._apply_engram_table_freeze(m4, 0.05, None)
    assert eff4 == pytest.approx(0.05)
    assert m4.engram_table.engram_hash.weight.requires_grad is True
    assert m4.engram_table.engram_uni.weight.requires_grad is True

    # Forwarding into build_optimizer (both when engram_uni_lr_mult is supported and when not)
    orig_build_opt = train_grpo.build_optimizer
    captured: list[dict[str, Any]] = []

    def _spy_build_opt_with_uni(
        model,
        *,
        engram_uni_lr_mult=None,
        engram_lazy_lion=False,
        **kw,
    ):
        captured.append(
            {
                "engram_uni_lr_mult": engram_uni_lr_mult,
                "engram_lazy_lion": engram_lazy_lion,
                "hash_req_grad": model.engram_table.engram_hash.weight.requires_grad,
                "uni_req_grad": model.engram_table.engram_uni.weight.requires_grad,
            }
        )
        return orig_build_opt(model, engram_lazy_lion=engram_lazy_lion, **kw)

    m_ckpt, cfg_ckpt = _tiny_v5_model(
        use_engram=True,
        engram_2gram_primes=(101, 103, 107, 109),
        engram_3gram_primes=(127, 131, 137, 139),
    )
    ckpt = tmp_path / "engram_v5.pt"
    _save_ckpt(ckpt, m_ckpt, cfg_ckpt)
    monkeypatch.setattr(train_grpo, "build_optimizer", _spy_build_opt_with_uni)

    args = train_grpo.parse_args(
        [
            "--ckpt", str(ckpt),
            "--out-dir", str(tmp_path / "out_uni"),
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-fused-ops",
            "--max-steps", "1",
            "--prompts-per-step", "1",
            "--group-size", "2",
            "--rollout-batch-size", "2",
            "--max-resample-attempts", "0",
            "--no-mask-overlong",
            "--max-new-tokens", "2",
            "--max-seq-len", "64",
            "--min-loops", "2",
            "--max-loops", "2",
            "--kl-coef", "0.0",
            "--engram-lr-mult", "0.0",
            "--engram-uni-lr-mult", "0.3",
            "--engram-lazy-lion",
            "--eval-every", "0",
            "--save-every", "0",
        ]
    )
    train_grpo.train_grpo(args, tokenizer=_TinyTokenizer())
    assert len(captured) == 1
    assert captured[0]["engram_uni_lr_mult"] == pytest.approx(0.3)
    assert captured[0]["engram_lazy_lion"] is True
    assert captured[0]["hash_req_grad"] is False
    assert captured[0]["uni_req_grad"] is True

    # Real optim.build_optimizer activates lazy_lion on engram_tables when --engram-lazy-lion is set.
    m5 = _engram_model()
    opt_ll = orig_build_opt(
        m5, optimizer_name="adamw", lr=1e-4, engram_lr_mult=0.5, engram_lazy_lion=True
    )
    eng_groups = [g for g in opt_ll.param_groups if g.get("name") == "engram_tables"]
    assert eng_groups and eng_groups[0]["lazy_lion"] is True


# ---------------------------------------------------------------------------
# 5. P1-03: strict has_shortlist gating of n_flat / n_ref
# ---------------------------------------------------------------------------


def test_p1_03_normed_h_allocation_and_copy_gated_on_has_shortlist():
    """When `head_shortlist is None`, unused `final_normed_hidden` must never be sliced/cat/copied."""
    torch.manual_seed(11)

    class _PoisonNormedHidden:
        """Raises immediately if indexed/sliced or `.to()`-copied when shortlist is inactive."""

        def __getitem__(self, item):
            raise AssertionError(f"final_normed_hidden sliced while has_shortlist=False: {item}")

        def to(self, *args, **kwargs):
            raise AssertionError("final_normed_hidden .to() called while has_shortlist=False")

    class _Wrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.tok_emb = inner.tok_emb
            self.vocab_bias = getattr(inner, "vocab_bias", None)
            self.use_quad_rbf_head = getattr(inner, "use_quad_rbf_head", False)
            self.quad_c_det = getattr(inner, "quad_c_det", None)
            self.head_shortlist = None

        def _project_logits_from_emb(self, *a, **kw):
            assert "normed_h" not in kw, "normed_h must not be passed when has_shortlist=False"
            return self.inner._project_logits_from_emb(*a, **kw)

        def _quad_weight_h2(self, dtype):
            return self.inner._quad_weight_h2(dtype)

        def _bounded_c_det(self, dtype):
            return self.inner._bounded_c_det(dtype)

        def forward(
            self,
            input_ids: torch.Tensor,
            *,
            num_loops: Optional[int] = None,
            return_logits: bool = True,
            return_final_hidden: bool = False,
        ) -> ModelOutput:
            out = self.inner(
                input_ids,
                num_loops=num_loops,
                return_logits=return_logits,
                return_final_hidden=return_final_hidden,
            )
            # Simulate v5 dispersion_loss_weight > 0 emitting final_normed_hidden even without shortlist.
            out.final_normed_hidden = _PoisonNormedHidden()  # type: ignore[assignment]
            return out

    base, _ = _tiny_v5_model(use_tiered_quad_head=False, dispersion_loss_weight=2e-3)
    wrapped = _Wrapper(base)
    wrapped.eval()

    prompt = [2, 5, 6, 7]
    comp = [8, 9, 10, 11]

    # None of these may touch `_PoisonNormedHidden` (no slice, no torch.cat, no .to()).
    lp_single = train_grpo.compute_completion_logprobs(
        wrapped, prompt, comp, num_loops=2, logprob_chunk_size=2, use_fused_logprob="off"
    )
    lp_batch = train_grpo.compute_completion_logprobs_batch(
        wrapped,
        [prompt, [2, 3]],
        [comp, [4, 5]],
        num_loops=2,
        logprob_chunk_size=2,
        use_fused_logprob="off",
    )
    kl_items = train_grpo._compute_chat_anchor_forward_kl_items(
        wrapped,
        wrapped,
        [(prompt, comp)],
        num_loops=2,
        device=torch.device("cpu"),
        ref_device=torch.device("cpu"),
        autocast_ctx=train_grpo.nullcontext,
        ref_autocast_ctx=train_grpo.nullcontext,
        logprob_chunk_size=2,
        temperature=1.0,
    )
    assert lp_single.shape == (4,)
    assert len(lp_batch) == 2 and torch.allclose(lp_batch[0], lp_single, atol=1e-5)
    assert kl_items[0] is not None and torch.allclose(
        kl_items[0], torch.zeros_like(kl_items[0]), atol=1e-5
    )


# ---------------------------------------------------------------------------
# 6. P1-14: single-call fused_linear_logprob dispatch + parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("return_entropy", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 1.35])
def test_p1_14_single_call_fused_linear_logprob_dispatch_and_parity(
    monkeypatch, return_entropy: bool, temperature: float
):
    """`fused_linear_logprob` must be called ONCE over full `total_c` (not ceil(N/cs) micro-calls)."""
    torch.manual_seed(19)
    model, _ = _tiny_v5_model(use_tiered_quad_head=False, use_oec=True, use_hadasmooth=True)
    model.train()

    calls: list[dict[str, Any]] = []
    orig_fused = train_grpo.fused_linear_logprob

    def _spy_fused(h, w, tgt, **kw):
        calls.append({"n_rows": int(h.shape[0]), "chunk_size": kw.get("chunk_size")})
        return orig_fused(h, w, tgt, **kw)

    monkeypatch.setattr(train_grpo, "fused_linear_logprob", _spy_fused)

    p1, c1 = [2, 5, 6], [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]  # c_len=11
    p2, c2 = [2, 3], [18, 19, 20, 21]  # total_c=15

    # Single path: chunk_size=2 with c_len=11 -> EXACTLY 1 fused_linear_logprob call!
    calls.clear()
    out_on = train_grpo.compute_completion_logprobs(
        model,
        p1,
        c1,
        num_loops=2,
        logprob_chunk_size=2,
        temperature=temperature,
        use_fused_logprob="on",
        return_entropy=return_entropy,
    )
    assert len(calls) == 1, f"expected 1 fused call, got {len(calls)}: {calls}"
    assert calls[0] == {"n_rows": 11, "chunk_size": 2}

    out_off = train_grpo.compute_completion_logprobs(
        model,
        p1,
        c1,
        num_loops=2,
        logprob_chunk_size=2,
        temperature=temperature,
        use_fused_logprob="off",
        return_entropy=return_entropy,
    )
    if return_entropy:
        assert torch.allclose(out_on[0], out_off[0], atol=2e-5, rtol=2e-5)
        assert torch.allclose(out_on[1], out_off[1], atol=2e-5, rtol=2e-5)
    else:
        assert torch.allclose(out_on, out_off, atol=2e-5, rtol=2e-5)

    # Batch path: chunk_size=2 with total_c=15 -> EXACTLY 1 fused_linear_logprob call!
    calls.clear()
    b_on = train_grpo.compute_completion_logprobs_batch(
        model,
        [p1, p2],
        [c1, c2],
        num_loops=2,
        logprob_chunk_size=2,
        temperature=temperature,
        use_fused_logprob="on",
        return_entropy=return_entropy,
    )
    assert len(calls) == 1, f"expected 1 fused call, got {len(calls)}: {calls}"
    assert calls[0] == {"n_rows": 15, "chunk_size": 2}

    b_off = train_grpo.compute_completion_logprobs_batch(
        model,
        [p1, p2],
        [c1, c2],
        num_loops=2,
        logprob_chunk_size=2,
        temperature=temperature,
        use_fused_logprob="off",
        return_entropy=return_entropy,
    )
    if return_entropy:
        for a, b in zip(b_on[0], b_off[0]):
            assert torch.allclose(a, b, atol=2e-5, rtol=2e-5)
        for a, b in zip(b_on[1], b_off[1]):
            assert torch.allclose(a, b, atol=2e-5, rtol=2e-5)
    else:
        for a, b in zip(b_on, b_off):
            assert torch.allclose(a, b, atol=2e-5, rtol=2e-5)

    # Backward gradient parity on batch path (Quad + OEC + HadaSmooth + entropy)
    def _batch_grads(mode: str) -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        res = train_grpo.compute_completion_logprobs_batch(
            model,
            [p1, p2],
            [c1, c2],
            num_loops=2,
            logprob_chunk_size=2,
            temperature=temperature,
            use_fused_logprob=mode,
            return_entropy=return_entropy,
        )
        if return_entropy:
            loss = sum(lp.sum() - 0.1 * ent.sum() for lp, ent in zip(res[0], res[1]))
        else:
            loss = sum(lp.sum() for lp in res)
        loss.backward()
        return {
            "tok_emb.weight": model.tok_emb.weight.grad.detach().clone(),
            "quad_c_det": model.quad_c_det.grad.detach().clone(),
        }

    g_on = _batch_grads("on")
    g_off = _batch_grads("off")
    for k in g_on:
        assert g_off[k].abs().max() > 0
        assert torch.allclose(g_on[k], g_off[k], atol=2e-5, rtol=2e-4)

    # Mode resolution with use_fused_ops=False disables auto while keeping explicit on.
    class _FakeCudaTensor:
        is_cuda = True

    monkeypatch.setattr(train_grpo, "has_triton_ce", lambda: True)
    assert train_grpo._resolve_use_fused_logprob("auto", _FakeCudaTensor(), use_fused_ops=True) is True
    assert train_grpo._resolve_use_fused_logprob("auto", _FakeCudaTensor(), use_fused_ops=False) is False
    assert train_grpo._resolve_use_fused_logprob("on", _FakeCudaTensor(), use_fused_ops=False) is True


# ---------------------------------------------------------------------------
# 7. P1-15: ref before FP8 + inter-epoch FP8 refresh & project_quad_c_det_ mutant
# ---------------------------------------------------------------------------


def test_p1_15_ref_before_fp8_and_inter_epoch_refresh_and_skip_mutant(
    tmp_path: Path, monkeypatch
):
    torch.manual_seed(0)
    model_init, cfg = _tiny_v5_model(use_quad_rbf_head=True)
    ckpt = tmp_path / "init.pt"
    _save_ckpt(ckpt, model_init, cfg)
    tok = _TinyTokenizer()

    events: list[str] = []
    fp8_tagged = {"policy_wrapped": False}
    orig_build_ref = train_grpo.build_frozen_ref_model
    orig_accum = train_grpo.accumulate_grpo_microbatch_grads

    def _spy_build_ref(policy_model, cfg_arg, **kw):
        assert not getattr(policy_model, "_fake_fp8_applied", False), (
            "build_frozen_ref_model must run BEFORE apply_fp8_training!"
        )
        events.append("build_ref")
        return orig_build_ref(policy_model, cfg_arg, **kw)

    def _spy_apply_fp8(m, **kw):
        m._fake_fp8_applied = True
        fp8_tagged["policy_wrapped"] = True
        events.append("apply_fp8")
        return {"converted": 2, "skipped": 0}

    def _spy_refresh_fp8(m):
        events.append("refresh_fp8")
        return 2

    epoch_counter = {"i": 0}
    orig_proj = model_init.__class__.project_quad_c_det_

    def _spy_project_quad(self, skip=None):
        is_skip = bool(skip.item()) if skip is not None else False
        events.append(f"project_quad(skip={is_skip})")
        return orig_proj(self, skip=skip)

    def _spy_accum(m, *a, **kw):
        idx = epoch_counter["i"]
        epoch_counter["i"] += 1
        events.append(f"accum_epoch_{idx}")
        return orig_accum(m, *a, **kw)

    score_n = {"n": 0}

    def _fake_score(*a, **kw):
        score_n["n"] += 1
        ok = (score_n["n"] % 2) == 0
        return _rb(1.15 if ok else 0.15, correct=ok)

    monkeypatch.setattr(train_grpo, "build_frozen_ref_model", _spy_build_ref)
    monkeypatch.setattr(train_grpo, "apply_fp8_training", _spy_apply_fp8)
    monkeypatch.setattr(train_grpo, "refresh_fp8_weights", _spy_refresh_fp8)
    monkeypatch.setattr(train_grpo, "accumulate_grpo_microbatch_grads", _spy_accum)
    monkeypatch.setattr(train_grpo, "score_grpo_response", _fake_score)
    monkeypatch.setattr(model_init.__class__, "project_quad_c_det_", _spy_project_quad)

    # (A) 3 non-skipped GRPO epochs with --fp8 and --kl-coef 0.05:
    args = train_grpo.parse_args(
        [
            "--ckpt", str(ckpt),
            "--out-dir", str(tmp_path / "out_epochs3"),
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-fused-ops",
            "--fp8",
            "--grpo-epochs", "3",
            "--max-steps", "1",
            "--max-new-tokens", "4",
            "--max-seq-len", "64",
            "--prompts-per-step", "1",
            "--group-size", "2",
            "--rollout-batch-size", "2",
            "--min-loops", "2",
            "--max-loops", "2",
            "--kl-coef", "0.05",
            "--no-mask-overlong",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every", "0",
            "--lr", "1e-4",
        ]
    )
    res = train_grpo.train_grpo(args, tokenizer=tok)
    assert res["opt_steps"] == 3
    assert fp8_tagged["policy_wrapped"] is True
    # Strict ordering: build_ref BEFORE apply_fp8 BEFORE initial refresh_fp8.
    assert events.index("build_ref") < events.index("apply_fp8") < events.index("refresh_fp8")
    # Inter-epoch ordering: between epoch 0 & 1 and between epoch 1 & 2, BOTH
    # project_quad and refresh_fp8 must run!
    i0 = events.index("accum_epoch_0")
    i1 = events.index("accum_epoch_1")
    i2 = events.index("accum_epoch_2")
    between_0_1 = events[i0 + 1 : i1]
    between_1_2 = events[i1 + 1 : i2]
    after_2 = events[i2 + 1 :]
    assert "refresh_fp8" in between_0_1 and any(e.startswith("project_quad(skip=False)") for e in between_0_1)
    assert "refresh_fp8" in between_1_2 and any(e.startswith("project_quad(skip=False)") for e in between_1_2)
    assert "refresh_fp8" in after_2 and any(e.startswith("project_quad(skip=False)") for e in after_2)

    # (B) Skipped-epoch mutant: epoch 0 has NaN grad (must NOT refresh FP8 or move
    # raw quad_c_det before epoch 1), epoch 1 is finite (must refresh + project after).
    events.clear()
    epoch_counter["i"] = 0
    seen_qcd_at_epoch1: list[float] = []

    def _mutant_accum(m, *a, **kw):
        idx = epoch_counter["i"]
        epoch_counter["i"] += 1
        events.append(f"accum_epoch_{idx}")
        out = orig_accum(m, *a, **kw)
        raw = train_grpo.unwrap_model(m)
        if idx == 0:
            # Put raw quad_c_det out of bounds and inject NaN gradient so epoch 0 is skipped.
            with torch.no_grad():
                raw.quad_c_det.fill_(5.0)
            for p in raw.parameters():
                if p.grad is not None:
                    p.grad.fill_(float("nan"))
                    break
        elif idx == 1:
            # Epoch 0 was skipped: quad_c_det MUST still be exact 5.0 entering epoch 1!
            seen_qcd_at_epoch1.append(float(raw.quad_c_det.detach().item()))
        return out

    monkeypatch.setattr(train_grpo, "accumulate_grpo_microbatch_grads", _mutant_accum)
    args_mut = train_grpo.parse_args(
        [
            "--ckpt", str(ckpt),
            "--out-dir", str(tmp_path / "out_skip_mut"),
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-fused-ops",
            "--fp8",
            "--grpo-epochs", "2",
            "--max-steps", "1",
            "--max-new-tokens", "4",
            "--max-seq-len", "64",
            "--prompts-per-step", "1",
            "--group-size", "2",
            "--rollout-batch-size", "2",
            "--min-loops", "2",
            "--max-loops", "2",
            "--kl-coef", "0.0",
            "--no-mask-overlong",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every", "0",
            "--lr", "1e-4",
        ]
    )
    res_mut = train_grpo.train_grpo(args_mut, tokenizer=tok)
    assert res_mut["opt_steps"] == 1  # only epoch 1 was a real step
    i0 = events.index("accum_epoch_0")
    i1 = events.index("accum_epoch_1")
    between_0_1 = events[i0 + 1 : i1]
    after_1 = events[i1 + 1 :]
    assert "refresh_fp8" not in between_0_1, f"skipped epoch 0 must not refresh FP8: {between_0_1}"
    assert seen_qcd_at_epoch1 == [pytest.approx(5.0)]
    assert "refresh_fp8" in after_1

    # (C) All-skipped mutant: both epochs NaN -> 0 post-epoch refreshes and quad_c_det preserved.
    events.clear()
    epoch_counter["i"] = 0
    captured_models: list[nn.Module] = []

    def _all_skip_accum(m, *a, **kw):
        idx = epoch_counter["i"]
        epoch_counter["i"] += 1
        events.append(f"accum_epoch_{idx}")
        out = orig_accum(m, *a, **kw)
        raw = train_grpo.unwrap_model(m)
        captured_models.append(raw)
        if idx == 0:
            with torch.no_grad():
                raw.quad_c_det.fill_(5.0)
        for p in raw.parameters():
            if p.grad is not None:
                p.grad.fill_(float("nan"))
                break
        return out

    monkeypatch.setattr(train_grpo, "accumulate_grpo_microbatch_grads", _all_skip_accum)
    res_all_skip = train_grpo.train_grpo(
        train_grpo.parse_args(
            [
                "--ckpt", str(ckpt),
                "--out-dir", str(tmp_path / "out_all_skip"),
                "--device", "cpu",
                "--dtype", "fp32",
                "--no-fused-ops",
                "--fp8",
                "--grpo-epochs", "2",
                "--max-steps", "1",
                "--max-new-tokens", "4",
                "--max-seq-len", "64",
                "--prompts-per-step", "1",
                "--group-size", "2",
                "--rollout-batch-size", "2",
                "--min-loops", "2",
                "--max-loops", "2",
                "--kl-coef", "0.0",
                "--no-mask-overlong",
                "--log-every", "1",
                "--eval-every", "0",
                "--save-every", "0",
                "--lr", "1e-4",
            ]
        ),
        tokenizer=tok,
    )
    assert res_all_skip["opt_steps"] == 0
    i0 = events.index("accum_epoch_0")
    assert "refresh_fp8" not in events[i0 + 1 :]
    assert float(captured_models[-1].quad_c_det.detach().item()) == pytest.approx(5.0)
    assert QUAD_C_DET_PROJ_MIN < QUAD_C_DET_PROJ_MAX < 5.0


# ---------------------------------------------------------------------------
# 8. P2: single-pass logsumexp in _sample_next_token + loop_mtp_proj stripping
# ---------------------------------------------------------------------------


def test_p2_sample_next_token_single_pass_lse_and_parity(monkeypatch):
    """`_sample_next_token` uses single-pass LSE (no redundant softmax+lse) with exact logprobs."""
    torch.manual_seed(42)
    logits = torch.randn(8, 32, dtype=torch.float32) * 2.5
    logits_shifted = logits + 1e4
    logits_masked = logits.clone()
    logits_masked[:, -4:] = float("-inf")

    # (a) Default GRPO path (top_p=1.0, return_logprob=True): 1 logsumexp, 0 softmax calls!
    counts = {"lse": 0, "softmax": 0}
    orig_lse = torch.logsumexp
    orig_sm = torch.softmax

    def _spy_lse(*a, **kw):
        counts["lse"] += 1
        return orig_lse(*a, **kw)

    def _spy_sm(*a, **kw):
        counts["softmax"] += 1
        return orig_sm(*a, **kw)

    monkeypatch.setattr(torch, "logsumexp", _spy_lse)
    monkeypatch.setattr(torch, "softmax", _spy_sm)

    for lg, tol in ((logits, 1e-5), (logits_shifted, 2e-3), (logits_masked, 1e-5)):
        for temp in (0.7, 1.0, 1.5):
            counts["lse"] = 0
            counts["softmax"] = 0
            gen = torch.Generator().manual_seed(123)
            toks, lps = train_grpo._sample_next_token(
                lg, temperature=temp, top_p=1.0, generator=gen, return_logprob=True
            )
            assert counts["lse"] == 1 and counts["softmax"] == 0, (temp, counts)
            assert lps is not None and torch.isfinite(lps).all()
            scaled = lg.float() / temp
            ref_lse_lp = scaled.gather(-1, toks.unsqueeze(-1)).squeeze(-1) - orig_lse(
                scaled, dim=-1
            )
            ref_lp = F.log_softmax(scaled, dim=-1).gather(
                -1, toks.unsqueeze(-1)
            ).squeeze(-1)
            assert torch.allclose(lps, ref_lse_lp, atol=1e-6, rtol=1e-6)
            assert torch.allclose(lps, ref_lp, atol=tol, rtol=tol)

    # (b) Full-vocab sort else branch (0 < top_p < 1, k >= vocab_size, return_logprob=True):
    # computes logsumexp ONCE (no second full-vocab logsumexp after sort).
    counts["lse"] = 0
    gen = torch.Generator().manual_seed(456)
    toks_p, lps_p = train_grpo._sample_next_token(
        logits, temperature=0.8, top_p=0.9, top_k_prefilter=64, generator=gen, return_logprob=True
    )
    assert counts["lse"] == 1
    assert lps_p is not None
    ref_p = F.log_softmax(logits / 0.8, dim=-1).gather(-1, toks_p.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lps_p, ref_p, atol=1e-5, rtol=1e-5)

    # (c) top_k_prefilter < vocab_size (both avoid_host_sync False/True) + greedy T=0.0
    for avoid_sync in (False, True):
        gen = torch.Generator().manual_seed(789)
        toks_k, lps_k = train_grpo._sample_next_token(
            logits,
            temperature=0.9,
            top_p=0.95,
            top_k_prefilter=8,
            generator=gen,
            return_logprob=True,
            avoid_host_sync=avoid_sync,
        )
        assert lps_k is not None
        ref_k = F.log_softmax(logits / 0.9, dim=-1).gather(-1, toks_k.unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(lps_k, ref_k, atol=1e-5, rtol=1e-5)

    toks_g, lps_g = train_grpo._sample_next_token(
        logits, temperature=0.0, top_p=1.0, return_logprob=True
    )
    assert lps_g is not None
    ref_g = F.log_softmax(logits, dim=-1).gather(-1, toks_g.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lps_g, ref_g, atol=1e-5, rtol=1e-5)


def test_p2_loop_mtp_proj_stripped_gracefully_on_v5_checkpoint_load(tmp_path: Path):
    """Stage 1/2 v5 checkpoints with `loop_mtp_proj.weight` load cleanly into GRPO (`loop_mtp_weight=0.0`)."""
    torch.manual_seed(3)
    stage1_model, stage1_cfg = _tiny_v5_model(loop_mtp_weight=0.05)
    assert getattr(stage1_model, "loop_mtp_proj", None) is not None
    sd_stage1 = stage1_model.state_dict()
    assert "loop_mtp_proj.weight" in sd_stage1

    # Direct helper check into loop_mtp_weight=0.0 model
    grpo_model, _ = _tiny_v5_model(loop_mtp_weight=0.0)
    assert getattr(grpo_model, "loop_mtp_proj", None) is None
    train_grpo._load_model_state_dict_v5_compat(grpo_model, sd_stage1)
    assert "loop_mtp_proj.weight" in sd_stage1  # caller dict not mutated

    # Mutant: an unrelated unexpected key must still fail closed (strict=True).
    bad_sd = dict(sd_stage1)
    bad_sd["unexpected_bogus_param"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        train_grpo._load_model_state_dict_v5_compat(grpo_model, bad_sd)

    # End-to-end train_grpo load from Stage-1 v5 ckpt (both --ckpt and --ref-ckpt)
    ckpt_s1 = tmp_path / "stage1_v5.pt"
    _save_ckpt(ckpt_s1, stage1_model, stage1_cfg)
    args = train_grpo.parse_args(
        [
            "--ckpt", str(ckpt_s1),
            "--ref-ckpt", str(ckpt_s1),
            "--out-dir", str(tmp_path / "out_v5"),
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-fused-ops",
            "--max-steps", "1",
            "--prompts-per-step", "1",
            "--group-size", "2",
            "--rollout-batch-size", "2",
            "--max-resample-attempts", "0",
            "--no-mask-overlong",
            "--max-new-tokens", "2",
            "--max-seq-len", "64",
            "--min-loops", "2",
            "--max-loops", "2",
            "--kl-coef", "0.05",
            "--eval-every", "0",
            "--save-every", "0",
        ]
    )
    res = train_grpo.train_grpo(args, tokenizer=_TinyTokenizer())
    saved = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)
    assert "loop_mtp_proj.weight" not in saved["model_state_dict"]
    assert float(saved["config"]["loop_mtp_weight"]) == 0.0
