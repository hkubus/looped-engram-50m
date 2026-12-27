"""Comprehensive test suite for plain_50m, looped_50m, and looped_engram_50m."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from config import QWEN_VOCAB_SIZE, get_preset_config
from engram import EngramGate, EngramTable
from eval_mc import load_model_from_checkpoint, score_completion
from model import build_model, count_parameters, get_optimizer_param_groups
from tokenizer_utils import build_canonicalization_table, canonicalize_text, load_qwen_tokenizer
from train import parse_args, save_checkpoint, train


# Compact overrides for fast CPU forward/backward tests (preserves exact architecture).
_FAST_OVERRIDES = {
    "vocab_size": 512,
    "d_emb": 16,
    "dim": 64,
    "n_heads": 4,
    "n_kv_heads": 2,
    "d_ff": 128,
    "max_seq_len": 64,
    "n_layers": 4,
    "n_prelude_layers": 1,
    "n_core_layers": 2,
    "n_coda_layers": 1,
    "default_num_loops": 4,
    "max_loops": 8,
    "engram_d_head": 8,
    "engram_2gram_primes": (101, 103, 107, 109),
    "engram_3gram_primes": (211, 223, 227, 229),
    "engram_core_layer_idx": 0,
}


def _fast_model(variant: str):
    ov = dict(_FAST_OVERRIDES)
    if variant != "looped_engram_50m":
        ov.pop("engram_d_head")
        ov.pop("engram_2gram_primes")
        ov.pop("engram_3gram_primes")
        ov.pop("engram_core_layer_idx")
    if variant == "plain_50m":
        for k in ("n_prelude_layers", "n_core_layers", "n_coda_layers", "default_num_loops", "max_loops"):
            ov.pop(k)
    else:
        ov.pop("n_layers")
    return build_model(variant, load_canon_from_tokenizer=False, **ov)


def test_exact_iso_50m_backbone_and_100m_engram_param_counts():
    """All 3 variants must have ~50.0M backbone params (within 0.5%) and clean ~100M Engram split."""
    counts = {}
    for variant in ("plain_50m", "looped_50m", "looped_engram_50m"):
        model = build_model(variant, load_canon_from_tokenizer=False)
        counts[variant] = count_parameters(model)

    target_backbone = 50_000_000
    for variant, c in counts.items():
        bp = c["backbone_params"]
        assert abs(bp - target_backbone) / target_backbone < 0.005, (
            f"{variant} backbone_params={bp:,} outside 0.5% of 50M"
        )

    # All 3 variants within 0.5% of each other
    bps = [c["backbone_params"] for c in counts.values()]
    assert (max(bps) - min(bps)) / target_backbone < 0.005

    # looped_50m and looped_engram_50m share the exact same backbone param count
    assert counts["looped_50m"]["backbone_params"] == counts["looped_engram_50m"]["backbone_params"]

    # Engram params cleanly separated
    assert counts["plain_50m"]["engram_params"] == 0
    assert counts["looped_50m"]["engram_params"] == 0
    et = counts["looped_engram_50m"]["engram_table_params"]
    assert abs(et - 100_000_000) / 100_000_000 < 0.01, f"engram_table_params={et:,} outside 1% of 100M"
    assert (
        counts["looped_engram_50m"]["backbone_params"]
        + counts["looped_engram_50m"]["engram_params"]
        == counts["looped_engram_50m"]["total_params"]
    )

    # Per-loop RMSNorm scales + learned loop-step embeddings < 0.2M params
    m_looped = build_model("looped_50m", load_canon_from_tokenizer=False)
    per_loop_light = (
        m_looped.loop_step_emb.weight.numel()
        + m_looped.loop_attn_scales.numel()
        + m_looped.loop_ffn_scales.numel()
    )
    assert per_loop_light < 200_000, f"per-loop norms/embeddings={per_loop_light:,} >= 200k"


def test_tokenizer_canonicalization_table():
    """Verify Qwen tokenizer canonicalization (NFKC + lowercase + strip) and cache parity."""
    assert canonicalize_text("  Hello  ") == "hello"
    assert canonicalize_text("ﬁle") == "file"  # NFKC ligature

    tok = load_qwen_tokenizer(local_files_only=True)
    assert QWEN_VOCAB_SIZE == 248_320
    table, num_canon = build_canonicalization_table(tokenizer=tok, vocab_size=QWEN_VOCAB_SIZE)
    assert table.shape == (QWEN_VOCAB_SIZE,)
    # builder returns a torch-free int64 numpy array
    assert table.dtype == np.int64
    assert 100_000 < num_canon < QWEN_VOCAB_SIZE

    # Unused padding IDs above len(tok) map to 0
    assert int(table[QWEN_VOCAB_SIZE - 1]) == 0

    # Equivalent tokens (case / leading space) map to identical canonical ID
    id_a = tok.encode("hello", add_special_tokens=False)
    id_b = tok.encode(" Hello", add_special_tokens=False)
    id_c = tok.encode("HELLO", add_special_tokens=False)
    if len(id_a) == 1 and len(id_b) == 1 and len(id_c) == 1:
        assert int(table[id_a[0]]) == int(table[id_b[0]]) == int(table[id_c[0]])


@pytest.mark.parametrize("variant", ["plain_50m", "looped_50m", "looped_engram_50m"])
def test_strict_causality(variant: str):
    """Perturbing token t+1 must produce ZERO diff in logits at positions <= t."""
    torch.manual_seed(0)
    model = _fast_model(variant)
    model.eval()

    B, T = 2, 16
    x = torch.randint(0, 512, (B, T))
    with torch.no_grad():
        logits_orig = model(x).logits

    for t in (0, 1, 2, 3, 7, 14):
        x_mod = x.clone()
        x_mod[:, t + 1 :] = (x_mod[:, t + 1 :] + 17) % 512
        with torch.no_grad():
            logits_mod = model(x_mod).logits
        diff = (logits_orig[:, : t + 1] - logits_mod[:, : t + 1]).abs().max().item()
        assert diff == 0.0, f"{variant} violated strict causality at t={t}: max_diff={diff}"


def test_engram_table_and_gate_strict_causality():
    """Directly verify EngramTable N-grams and EngramGate Conv1D have zero future lookahead."""
    torch.manual_seed(1)
    tbl = EngramTable(
        vocab_size=256,
        d_head=8,
        primes_2gram=(101, 103, 107, 109),
        primes_3gram=(211, 223, 227, 229),
        dropout=0.0,
    ).eval()
    gate = EngramGate(engram_dim=64, dim=32, conv_kernel=4).eval()

    x = torch.randint(0, 256, (2, 12))
    h = torch.randn(2, 12, 32)
    with torch.no_grad():
        e_orig = tbl(x)
        y_orig = gate(h, e_orig)

    for t in (0, 1, 2, 3, 6, 10):
        x_mod = x.clone()
        x_mod[:, t + 1 :] = (x_mod[:, t + 1 :] + 13) % 256
        h_mod = h.clone()
        h_mod[:, t + 1 :] = torch.randn_like(h_mod[:, t + 1 :])
        with torch.no_grad():
            e_mod = tbl(x_mod)
            y_mod = gate(h_mod, e_mod)
        assert (e_orig[:, : t + 1] - e_mod[:, : t + 1]).abs().max().item() == 0.0
        assert (y_orig[:, : t + 1] - y_mod[:, : t + 1]).abs().max().item() == 0.0


def test_gradient_flow_all_components():
    """Verify gradients flow into prelude, core, coda, loop norms/embs, prelude gate, and Engram."""
    torch.manual_seed(2)
    model = _fast_model("looped_engram_50m")
    model.train()

    x = torch.randint(0, 512, (2, 16))
    y = torch.randint(0, 512, (2, 16))
    out = model(x, targets=y)
    assert out.loss is not None
    assert out.exit_losses is not None and len(out.exit_losses) == 4
    out.loss.backward()

    required_grad_prefixes = [
        "tok_emb.",
        "emb_proj_in.",
        "emb_proj_out.",
        "final_norm.",
        "prelude.0.",
        "core.0.",
        "core.1.",
        "coda.0.",
        "loop_step_emb.",
        "loop_attn_scales",
        "loop_ffn_scales",
        "prelude_gate.gate_proj.",
        "prelude_gate.h_norm.",
        "prelude_gate.p_norm.",
        "engram_table.table.",
        "engram_post_prelude.k_proj.",
        "engram_post_prelude.v_proj.",
        "engram_post_prelude.dw_conv.",
        "engram_core_gate.k_proj.",
        "engram_core_gate.v_proj.",
        "engram_core_gate.dw_conv.",
    ]

    for prefix in required_grad_prefixes:
        matched = [
            (n, p)
            for n, p in model.named_parameters()
            if n.startswith(prefix)
        ]
        assert matched, f"No parameter matched prefix {prefix!r}"
        for n, p in matched:
            assert p.grad is not None, f"Missing grad for {n}"
            assert p.grad.abs().sum().item() > 0.0, f"Zero grad for {n}"

    # Verify optimizer param groups isolate Engram tables cleanly
    groups = get_optimizer_param_groups(
        model, lr=1e-3, weight_decay=0.1, engram_lr_mult=5.0, engram_weight_decay=0.0
    )
    by_name = {g["name"]: g for g in groups}
    assert "engram_tables" in by_name
    assert by_name["engram_tables"]["lr"] == pytest.approx(5e-3)
    assert by_name["engram_tables"]["weight_decay"] == 0.0
    assert len(by_name["engram_tables"]["params"]) == 1
    assert by_name["engram_tables"]["params"][0].shape[0] == model.engram_table.total_rows


def test_variable_num_loops_and_checkpoint_parity(tmp_path: Path):
    """Verify R=2, 4, 6 inference and exact checkpoint save/load parity."""
    torch.manual_seed(3)
    model = _fast_model("looped_engram_50m")
    model.eval()
    x = torch.randint(0, 512, (2, 12))

    logits_by_r = {}
    with torch.no_grad():
        for r in (2, 4, 6):
            logits_by_r[r] = model(x, num_loops=r).logits

    # Different loop counts produce distinct outputs
    assert (logits_by_r[2] - logits_by_r[4]).abs().max().item() > 1e-4
    assert (logits_by_r[4] - logits_by_r[6]).abs().max().item() > 1e-4

    # Save & reload checkpoint and confirm exact parity for R=2, 4, 6
    ckpt = tmp_path / "test_ckpt.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(
        ckpt, model, opt, model.cfg, step=5, tokens_seen=128, val_ppl=100.0,
        param_counts=count_parameters(model),
    )
    reloaded, _ = load_model_from_checkpoint(ckpt, torch.device("cpu"))
    with torch.no_grad():
        for r in (2, 4, 6):
            rel_logits = reloaded(x, num_loops=r).logits
            max_diff = (logits_by_r[r] - rel_logits).abs().max().item()
            assert max_diff == 0.0, f"Checkpoint parity failed for R={r}: max_diff={max_diff}"


def test_train_5_step_cpu_smoke_and_eval_reload(tmp_path: Path):
    """Run a 5-step CPU smoke test of train.py on synthetic tokens and verify checkpoint reload."""
    out_dir = tmp_path / "smoke_run"
    args = parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(out_dir),
            "--synthetic",
            "--small-engram-for-test",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--grad-checkpoint",
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--max-steps", "5",
            "--val-batches", "2",
            "--log-every", "1",
            "--eval-every", "5",
            "--save-every", "5",
        ]
    )
    summary = train(args)
    assert summary["steps"] == 5
    assert summary["tokens_seen"] == 5 * 2 * 2 * 32
    assert (out_dir / "ckpt_final.pt").exists()
    assert (out_dir / "ckpt_best.pt").exists()
    assert (out_dir / "metrics.jsonl").exists()

    lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 6  # 5 train steps + 1 eval line
    assert json.loads(lines[-1])["val_ppl"] > 0

    # Reload checkpoint and score a completion with Qwen tokenizer at R=2 and R=4
    reloaded, cfg = load_model_from_checkpoint(out_dir / "ckpt_final.pt", torch.device("cpu"))
    tok = load_qwen_tokenizer(local_files_only=True)
    from contextlib import nullcontext

    s2_raw, s2_norm = score_completion(
        reloaded, tok, "The capital of France is", " Paris.", torch.device("cpu"),
        cfg.max_seq_len, num_loops=2, autocast_ctx=nullcontext,
    )
    s4_raw, s4_norm = score_completion(
        reloaded, tok, "The capital of France is", " Paris.", torch.device("cpu"),
        cfg.max_seq_len, num_loops=4, autocast_ctx=nullcontext,
    )
    assert s2_raw < 0.0 and s4_raw < 0.0
    assert s2_norm < 0.0 and s4_norm < 0.0
    assert s2_raw != s4_raw
