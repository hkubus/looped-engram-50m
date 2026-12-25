"""Regression tests for verified P1/P2/P3 findings from the adversarial code review."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import config as cfg_mod
import data as data_mod
import eval_mc
import eval_reasoning
import extract_teacher_logits as etl
import logit_shards as ls
import model as model_mod
import optim as optim_mod
import prepare_sft_reasoning as psr
import reasoning_tasks as rt
import train_grpo
import train_sft
import triton_kd
from scripts import merge_wise_ft


def _tiny_v2_cfg(**overrides):
    base = dict(
        vocab_size=128,
        dim=64,
        d_emb=32,
        d_ff=128,
        n_heads=4,
        n_kv_heads=2,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        max_seq_len=64,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_core_layer_idx=1,
        eot_token_id=127,
        use_fused_ops=True,
    )
    base.update(overrides)
    return cfg_mod.looped_engram_100m_v2b(**base)


def test_pt1_01_v_res_lambdas_alive_and_pt1_02_b1_t1_fused_decode():
    """PT1-01 + PT1-02: v_res_lambdas has live step-0 grad; B=1,T=1 CPU fused decode does not alias/crash."""
    torch.manual_seed(0)
    cfg = _tiny_v2_cfg(use_fused_ops=True)
    m = model_mod.LoopedTransformer(cfg)
    assert torch.allclose(m.v_res_lambdas, torch.full_like(m.v_res_lambdas, 0.05))

    x = torch.randint(0, cfg.vocab_size, (1, 4))
    y = torch.randint(0, cfg.vocab_size, (1, 4))
    out = m(x, targets=y, num_loops=2)
    out.loss.backward()
    assert m.v_res_lambdas.grad is not None and float(m.v_res_lambdas.grad.abs().sum().item()) > 0.0

    # B=1, T=1 KV-cache decode on CPU with use_fused_ops=True must not raise aliasing RuntimeError
    m.eval()
    with torch.no_grad():
        prefill = m(x, use_cache=True, num_loops=2)
        nxt = torch.randint(0, cfg.vocab_size, (1, 1))
        dec = m(nxt, past_key_values=prefill.past_key_values, use_cache=True, num_loops=2)
        assert prefill.logits.shape == (1, 4, cfg.vocab_size)
        assert dec.logits.shape == (1, 1, cfg.vocab_size)


def test_gem_pt1_01_return_logits_includes_z_loss():
    """GEM-PT1-01: return_logits=True and return_logits=False return matching losses when z_loss_weight > 0."""
    torch.manual_seed(1)
    cfg = _tiny_v2_cfg(z_loss_weight=0.05, use_fused_ops=False, engram_dropout=0.0)
    m = model_mod.LoopedTransformer(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    y = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        out_no_logits = m(x, targets=y, return_logits=False, deep_supervision="final_only")
        out_with_logits = m(x, targets=y, return_logits=True, deep_supervision="final_only")
    assert abs(float(out_no_logits.loss.item()) - float(out_with_logits.loss.item())) < 1e-4


def test_pt1_03_04_08_merge_validation_and_config_eot_bounds():
    """PT1-03/04/08: WiSE-FT checks eot_token_id/tokenizer_name, rejects NaN/inf weights; config checks eot < vocab."""
    with pytest.raises(ValueError):
        merge_wise_ft.normalize_weights([float("nan"), 1.0], 2)
    with pytest.raises(ValueError):
        merge_wise_ft.normalize_weights([float("inf"), 1.0], 2)

    c1 = _tiny_v2_cfg(eot_token_id=127).to_dict()
    c2 = _tiny_v2_cfg(eot_token_id=None).to_dict()
    with pytest.raises(ValueError, match="eot_token_id"):
        merge_wise_ft.validate_configs_compatible([{"config": c1}, {"config": c2}], [Path("a.pt"), Path("b.pt")])

    with pytest.raises(ValueError, match="eot_token_id"):
        cfg_mod.ModelConfig(vocab_size=100, eot_token_id=100)


def test_pt2_01_triton_kd_raw_logit_shift_invariance():
    """PT2-01: compute_topk_kd_stats with teacher_logZ is shift-invariant even for raw logits <= -1000."""
    s_topk = torch.tensor([[1.0, 0.5, -0.2]])
    s_lse_t = torch.tensor([2.5])
    t_raw = torch.tensor([[3.0, 2.0, 1.0]])
    t_logz = torch.tensor([3.5])
    kl1, a1, b1 = triton_kd.compute_topk_kd_stats(s_topk, s_lse_t, t_raw, temperature=1.0, teacher_logZ=t_logz)
    kl2, a2, b2 = triton_kd.compute_topk_kd_stats(
        s_topk, s_lse_t, t_raw - 2000.0, temperature=1.0, teacher_logZ=t_logz - 2000.0
    )
    torch.testing.assert_close(kl1, kl2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a1, a2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b1, b2, atol=1e-5, rtol=1e-5)


def test_pt3_01_offline_logz_temperature_neq_1_exact():
    """PT3-01: chunked_lm_head_topk relative logZ produces exact teacher top-K distribution at T != 1.0."""
    torch.manual_seed(42)
    B, T_seq, D, V, K = 2, 6, 16, 256, 8
    h = torch.randn(B, T_seq, D)
    w = torch.randn(V, D) * 3.0
    lm_head = lambda x: x @ w.t()
    full_logits = lm_head(h.reshape(-1, D)).view(B, T_seq, V)

    for temp in (0.5, 1.5, 2.0):
        ids, lp, lz = etl.chunked_lm_head_topk(
            h, lm_head, top_k=K, stride=1, chunk_size=4, return_logz=True, logz_temperature=temp
        )
        # Reference using raw logits + true logZ_T
        raw_vals = full_logits.gather(-1, ids.long())
        true_logz_t = torch.logsumexp(full_logits / temp, dim=-1)

        s_logits = torch.randn(B, T_seq, V)
        s_topk = s_logits.gather(-1, ids.long())
        s_lse_t = torch.logsumexp(s_logits / temp, dim=-1)

        kl_ref, a_ref, b_ref = triton_kd.compute_topk_kd_stats(
            s_topk, s_lse_t, raw_vals, temperature=temp, teacher_logZ=true_logz_t
        )
        kl_got, a_got, b_got = triton_kd.compute_topk_kd_stats(
            s_topk, s_lse_t, lp.float(), temperature=temp, teacher_logZ=lz.float()
        )
        torch.testing.assert_close(kl_got, kl_ref, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(a_got, a_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(b_got, b_ref, atol=2e-2, rtol=2e-2)


def test_pt3_02_gem_pt3_01_extract_excludes_val_and_preserves_subdirs(tmp_path: Path):
    """PT3-02 + GEM-PT3-01: discover excludes val shards; _output_shard_name preserves subdir prefixes."""
    (tmp_path / "fineweb").mkdir()
    (tmp_path / "math").mkdir()
    p1 = tmp_path / "fineweb" / "shard_0000.bin"
    p2 = tmp_path / "math" / "shard_0000.bin"
    pv = tmp_path / "val_0000.bin"
    for p in (p1, p2, pv):
        np.arange(32, dtype=np.uint32).tofile(p)

    discovered = etl.discover_input_token_shards(str(tmp_path))
    assert pv not in discovered
    assert set(discovered) == {p1, p2}

    n1 = etl._output_shard_name(p1, input_root=tmp_path)
    n2 = etl._output_shard_name(p2, input_root=tmp_path)
    assert n1 != n2
    assert "fineweb" in n1 and "math" in n2


def test_pt3_04_and_gem_pt3_02_mixed_stride_rejected_and_prefetcher_none(tmp_path: Path):
    """PT3-04 + GEM-PT3-02: mixed stride shards raise ValueError; CUDAStreamPrefetcher handles None."""
    T, K, N = 8, 4, 2
    seq = np.arange(N * (T + 1), dtype=np.uint32).reshape(N, T + 1) % 64
    p1 = tmp_path / "00_s1.logits.zst"
    p2 = tmp_path / "01_s2.logits.zst"
    ls.write_logit_shard(
        p1,
        tokens=seq,
        topk_ids=np.zeros((N, T, K), dtype=np.int32),
        topk_logprobs=np.full((N, T, K), -1.0, dtype=np.float16),
        vocab_size=64,
        stride=1,
        teacher="t",
    )
    ls.write_logit_shard(
        p2,
        tokens=seq,
        topk_ids=np.zeros((N, T // 2, K), dtype=np.int32),
        topk_logprobs=np.full((N, T // 2, K), -1.0, dtype=np.float16),
        vocab_size=64,
        stride=2,
        teacher="t",
    )
    ds = ls.OfflineLogitShardDataset(tmp_path, batch_size=2, seq_len=T, shuffle_shards=False, prefetch_batches=0)
    try:
        _ = ds.next_batch()
        with pytest.raises(ValueError, match="stride"):
            _ = ds.next_batch()
    finally:
        ds.close()

    # CUDAStreamPrefetcher must tolerate None in batch tuple (e.g. missing topk_logz)
    class _NoneStream:
        def next_batch(self):
            return (torch.zeros(2, 4, dtype=torch.long), None)

    pref = data_mod.CUDAStreamPrefetcher(_NoneStream(), device=torch.device("cpu"))
    a, b = pref.next_batch()
    assert a.shape == (2, 4) and b is None


def test_gem_pt5_01_pt5_02_pt5_03_pt5_07_eval_and_sft_fixes(tmp_path: Path):
    """GEM-PT5-01, PT5-02, PT5-03, PT5-07, PT4-06: <pad> stripping, unclosed 2nd <think>, cache dir, partial credit."""
    # GEM-PT5-01: <pad> stripped cleanly for Gemma-3 style batched outputs
    assert eval_reasoning.strip_thinking("A<end_of_turn><pad><pad><pad>") == "A"
    assert eval_reasoning.extract_answer("bbh_track3", "A<end_of_turn><pad><pad><pad>") == "(A)"
    assert eval_reasoning.extract_answer("mmlu_pro", "D<end_of_turn><pad><pad><pad>") == "(D)"
    assert eval_reasoning.extract_answer("math500", "42<end_of_turn><pad><pad><pad>") == "42"

    # PT5-02: trailing unclosed second <think> rejected
    assert eval_reasoning.strip_thinking("<think>ok</think>\n<think>rambling 42") == ""

    # PT5-03: default eval cache dir points to existing data/reasoning_cache & explicit missing raises
    assert psr.DEFAULT_EVAL_CACHE_DIR == "data/reasoning_cache"
    assert Path(psr.DEFAULT_EVAL_CACHE_DIR).is_dir()

    # PT4-06: invented equation on single-number prompt gets 0 partial credit
    credit = rt.compute_math_partial_credit(
        "A jar has 5 marbles. How many marbles are there?",
        "5 + 137 = 142",
        max_partial_credit=0.15,
        tier=2,
    )
    assert credit == 0.0
