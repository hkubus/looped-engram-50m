"""v3.1 merge + kernel + KD + TPU P0/P1 regression tests."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import merge_wise_ft as mw
import triton_ce
import losses


def _save_ckpt(path: Path, sd: dict, config: dict | None = None, **extra) -> Path:
    payload = {
        "config": config if config is not None else {"variant": "v4"},
        "step": 10,
        "tokens_seen": 100,
        "model_state_dict": sd,
    }
    payload.update(extra)
    torch.save(payload, path)
    return path


# ---------------------------------------------------------------------------
# merge_wise_ft: table-only retention, one-hot ft exemption, groups, policy
# ---------------------------------------------------------------------------


def test_merge_retention_table_only_excludes_ple(tmp_path: Path):
    base_sd = {
        "engram_table.engram_uni.weight": torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
        "engram_post_prelude.gate_proj.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "engram_post_prelude.out_proj.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "backbone.w": torch.ones(2, 2),
    }
    ft_sd = {
        "engram_table.engram_uni.weight": torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
        "engram_post_prelude.gate_proj.weight": torch.tensor([[0.0, 3.0], [3.0, 0.0]]),
        "engram_post_prelude.out_proj.weight": torch.tensor([[0.0, 2.0], [2.0, 0.0]]),
        "backbone.w": torch.ones(2, 2) * 3.0,
    }
    p1 = _save_ckpt(tmp_path / "a.pt", base_sd)
    p2 = _save_ckpt(tmp_path / "b.pt", ft_sd)
    res = mw.merge_checkpoints([p1, p2], tmp_path / "m.pt", alpha=0.5)
    probe = res["merge_meta"]["engram_retention"]
    assert probe["scope"] == "engram_table"
    assert probe["contested_rows"] == 0
    assert "engram_table.engram_uni.weight" in probe["per_key"]
    assert "engram_post_prelude.gate_proj.weight" not in probe["per_key"]
    assert "engram_post_prelude.gate_proj.weight" not in probe["source_weights_by_key"]
    assert (tmp_path / "m.pt").exists()


def test_merge_one_hot_ft_exemption_avoids_false_rejection(tmp_path: Path):
    # base rows have larger norm so merged=ft scores retention 0 without exemption.
    base_sd = {"engram_table.engram_uni.weight": torch.tensor([[2.0, 0.0]])}
    ft_sd = {"engram_table.engram_uni.weight": torch.tensor([[0.0, 1.0]])}
    p1 = _save_ckpt(tmp_path / "a.pt", base_sd)
    p2 = _save_ckpt(tmp_path / "b.pt", ft_sd)
    res = mw.merge_checkpoints(
        [p1, p2], tmp_path / "m.pt", alpha=0.5, engram_alpha=1.0, min_engram_retention=0.8
    )
    assert torch.equal(res["model_state_dict"]["engram_table.engram_uni.weight"], ft_sd["engram_table.engram_uni.weight"])
    assert res["merge_meta"]["engram_retention"]["retention"] == 1.0
    assert res["merge_meta"]["engram_retention"]["per_key"]["engram_table.engram_uni.weight"]["fast_path"] == "exempt_one_hot"
    # --keep-engram-from ft also passes.
    res_ft = mw.merge_checkpoints(
        [p1, p2], tmp_path / "mk.pt", alpha=0.5, keep_engram_from="ft"
    )
    assert torch.equal(res_ft["model_state_dict"]["engram_table.engram_uni.weight"], ft_sd["engram_table.engram_uni.weight"])
    # Blind averaging still rejects on equal-norm orthogonal rows.
    base_eq = {"engram_table.engram_uni.weight": torch.tensor([[1.0, 0.0]])}
    ft_eq = {"engram_table.engram_uni.weight": torch.tensor([[0.0, 1.0]])}
    q1 = _save_ckpt(tmp_path / "eq_a.pt", base_eq)
    q2 = _save_ckpt(tmp_path / "eq_b.pt", ft_eq)
    with pytest.raises(mw.RetentionGateError):
        mw.merge_checkpoints([q1, q2], tmp_path / "bad.pt", alpha=0.5)


def test_merge_named_component_groups_and_config_policy(tmp_path: Path):
    base_sd = {
        "tok_emb.weight": torch.full((2, 2), 1.0),
        "final_norm.weight": torch.full((2,), 1.0),
        "core.0.attn.qkv_proj.weight": torch.full((2, 2), 1.0),
        "step_cond.gate.weight": torch.full((2, 2), 1.0),
        "core.0.delta_gate_down.weight": torch.full((2, 2), 1.0),
        "engram_post_prelude.gate_proj.weight": torch.full((2, 2), 1.0),
        "engram_post_prelude.out_proj.weight": torch.full((2, 2), 1.0),
        "engram_post_prelude.h_norm.weight": torch.full((2,), 1.0),
        "engram_table.engram_uni.weight": torch.full((2, 2), 1.0),
    }
    ft_sd = {k: (v * 3.0) for k, v in base_sd.items()}
    cfg_base = {
        "variant": "v4",
        "default_num_loops": 8,
        "conformal_decay_floor": 0.0,
        "engram_pre_coda_loop_decay": None,
        "use_eot_doc_mask": False,
    }
    cfg_ft = {
        "variant": "v4",
        "default_num_loops": 8,
        "conformal_decay_floor": 0.25,
        "engram_pre_coda_loop_decay": 0.0,
        "use_eot_doc_mask": True,
        "max_trained_loops": 4,
    }
    p1 = _save_ckpt(tmp_path / "a.pt", base_sd, cfg_base)
    p2 = _save_ckpt(tmp_path / "b.pt", ft_sd, cfg_ft)
    with pytest.raises(ValueError, match="conformal_decay_floor"):
        mw.merge_checkpoints([p1, p2], tmp_path / "strict.pt", alpha=0.5)
    group_map = json.dumps(
        {
            "head": 0.2,
            "backbone": 0.4,
            "loop_ctrl": 0.6,
            "engram_ple": 0.8,
            "engram_table": 1.0,
        }
    )
    res = mw.merge_checkpoints(
        [p1, p2],
        tmp_path / "m.pt",
        alpha=0.5,
        component_alpha_map=group_map,
        config_merge_policy="v31",
    )
    sd = res["model_state_dict"]
    def _val(key, alpha):
        return 1.0 + (3.0 - 1.0) * alpha
    assert torch.allclose(sd["tok_emb.weight"], torch.full((2, 2), _val("tok_emb", 0.2)))
    assert torch.allclose(sd["final_norm.weight"], torch.full((2,), _val("final_norm", 0.2)))
    assert torch.allclose(sd["core.0.attn.qkv_proj.weight"], torch.full((2, 2), _val("q", 0.4)))
    assert torch.allclose(sd["step_cond.gate.weight"], torch.full((2, 2), _val("s", 0.6)))
    assert torch.allclose(sd["core.0.delta_gate_down.weight"], torch.full((2, 2), _val("d", 0.6)))
    assert torch.allclose(sd["engram_post_prelude.gate_proj.weight"], torch.full((2, 2), _val("g", 0.8)))
    assert torch.allclose(sd["engram_post_prelude.out_proj.weight"], torch.full((2, 2), _val("o", 0.8)))
    assert torch.allclose(sd["engram_post_prelude.h_norm.weight"], torch.full((2,), _val("h", 0.8)))
    assert torch.allclose(sd["engram_table.engram_uni.weight"], torch.full((2, 2), 3.0))
    out_cfg = res["config"]
    assert out_cfg["conformal_decay_floor"] == pytest.approx(0.25)
    assert out_cfg["engram_pre_coda_loop_decay"] == pytest.approx(0.0)
    assert out_cfg["use_eot_doc_mask"] is False
    assert out_cfg["max_trained_loops"] == 8
    # Regex quantifiers containing commas are not split.
    parsed = mw.parse_component_alpha_map(r"layers\.[0-3]{1,2}=0.2, head=0.3")
    assert len(parsed) == 2
    assert parsed[0][2] == pytest.approx(0.2) and parsed[1][2] == pytest.approx(0.3)


def test_merge_training_only_config_mismatch_wise_ft_clean(tmp_path: Path):
    # Regression: kaggle stage2 (engram_dropout=0.1) + sft_3b (engram_dropout=0.0)
    # aborted all 3 stage-2 wise-ft merges with CONFIG-ERROR. Training-only knobs
    # must warn, never abort; real architecture keys must still hard-reject.
    base_sd = {
        "backbone.w": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "engram_table.engram_uni.weight": torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
    }
    ft_sd = {
        "backbone.w": torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
        "engram_table.engram_uni.weight": torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
    }
    cfg_stage2 = {
        "variant": "v4",
        "engram_dropout": 0.1,
        "z_loss_weight": 0.0,
        "exit_weights": [0.10, 0.15, 0.25, 0.50],
        "r_min_sup": 0,
        "use_eot_doc_mask": False,
        "engram_freq_mask_tau": 8,
    }
    cfg_sft = dict(cfg_stage2)
    cfg_sft["engram_dropout"] = 0.0
    cfg_sft["z_loss_weight"] = 0.01
    p1 = _save_ckpt(tmp_path / "stage2.pt", base_sd, cfg_stage2)
    p2 = _save_ckpt(tmp_path / "sft_3b.pt", ft_sd, cfg_sft)
    # CLI exit code must be 0 (previously 2 / CONFIG-ERROR).
    with pytest.warns(RuntimeWarning, match="engram_dropout"):
        rc = mw.main([
            "--base-ckpt", str(p1), "--ft-ckpt", str(p2),
            "--alpha", "0.5", "--out", str(tmp_path / "merged.pt"),
            "--min-engram-retention", "0",
        ])
    assert rc == 0
    assert (tmp_path / "merged.pt").exists()
    # Merged config keeps the base (stage2) training-only values.
    out = torch.load(tmp_path / "merged.pt", map_location="cpu", weights_only=False)
    assert out["config"]["engram_dropout"] == 0.1
    assert out["config"]["z_loss_weight"] == 0.0
    # Real architecture keys still hard-reject (exit 2).
    cfg_bad = dict(cfg_sft)
    cfg_bad["dim"] = 999
    p3 = _save_ckpt(tmp_path / "bad.pt", ft_sd, cfg_bad)
    assert mw.main([
        "--base-ckpt", str(p1), "--ft-ckpt", str(p3),
        "--alpha", "0.5", "--out", str(tmp_path / "bad_out.pt"),
        "--min-engram-retention", "0",
    ]) == 2


def test_merge_streaming_parity_linear_ties_dare(tmp_path: Path):
    base_sd = {
        "core.0.attn.qkv_proj.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "tok_emb.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "step_cond.gate.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "engram_post_prelude.gate_proj.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "engram_table.engram_uni.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    }
    paths = []
    for i in range(4):
        sd = {
            k: (v * float(i + 1) if v.is_floating_point() else v.clone())
            for k, v in base_sd.items()
        }
        paths.append(_save_ckpt(tmp_path / f"c{i}.pt", sd))
    sds = [
        torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"]
        for p in paths
    ]
    weights = [1.0, 2.0, 3.0, 4.0]
    key_fn = lambda k: [0, 0, 0, 1] if mw.is_engram_key(k) else None
    for method, kwargs in (
        ("linear", {}),
        ("ties", {"ties_density": 0.5}),
        ("dare", {"dare_p": 0.5, "dare_seed": 7}),
    ):
        res = mw.merge_checkpoints(
            paths,
            tmp_path / f"s_{method}.pt",
            weights=weights,
            keep_engram_from="ft",
            min_engram_retention=0.0,
            merge_method=method,
            **kwargs,
        )
        assert res["merge_meta"]["streamed_soup"] is True
        ref = mw.merge_state_dicts(
            sds,
            weights,
            key_weight_fn=key_fn,
            merge_method=method,
            **kwargs,
        )
        for k, v in ref.items():
            assert torch.allclose(
                res["model_state_dict"][k].float(), v.float(), atol=1e-6
            ), f"{method}:{k}"


# ---------------------------------------------------------------------------
# triton_ce / losses kernel correctness + Wave-A subset
# ---------------------------------------------------------------------------


def test_fused_logprob_v0_quad_no_cdet_and_fp32_gradcheck():
    torch.manual_seed(0)
    N, D = 3, 4
    h = torch.randn(N, D, requires_grad=True)
    q = torch.randn(N, D, requires_grad=True)
    w0 = torch.empty(0, D, requires_grad=True)
    c = torch.tensor(0.1, requires_grad=True)
    t = torch.full((N,), -100, dtype=torch.long)
    lp, ent = losses.fused_linear_logprob(
        h, w0, t, quad_hidden=q, c_det=c, return_entropy=True,
        backend="chunked",
    )
    assert lp.shape == (N,) and torch.all(lp == 0.0)
    assert torch.all(ent == 0.0)
    (lp.sum() + ent.sum()).backward()
    for tns in (h, q, w0, c):
        assert tns.grad is not None and torch.all(tns.grad == 0.0)
    # direct custom op early-return (CPU) must return zeros_like, not empty_like
    h2 = torch.randn(N, D)
    q2 = torch.randn(N, D)
    w_zero = torch.empty(0, D)
    lse_zero = torch.full((N,), float("inf"))
    ent_zero = torch.zeros(N)
    fwd_lp, fwd_ent, fwd_lse = torch.ops.looped_engram.fused_linear_logprob_fwd(
        h2, q2, w_zero, None, c.detach(), t, -100, 1.0, False
    )
    assert fwd_lp.shape == (N,) and torch.all(fwd_lp == 0.0)
    bwd = torch.ops.looped_engram.fused_linear_logprob_bwd(
        torch.zeros(N), None, None, h2, q2, w_zero, None, c.detach(), t,
        lse_zero, ent_zero, -100, 1.0, False, True, True, True, True, False,
    )
    dh, dq, dw, db, dc = bwd
    for out in (dh, dq, dw, dc):
        assert torch.isfinite(out).all() and torch.all(out == 0.0)
    # Quad-RBF without c_det must raise clearly instead of substituting 0.05.
    with pytest.raises(ValueError, match="c_det"):
        losses.fused_linear_logprob(h.detach(), torch.randn(5, D), torch.zeros(N, dtype=torch.long), quad_hidden=q.detach())
    with pytest.raises(ValueError, match="c_det"):
        losses.chunked_quad_rbf_cross_entropy(
            h.detach(), q.detach(), torch.randn(5, D), torch.zeros(N, dtype=torch.long), backend="chunked"
        )
    with pytest.raises(ValueError, match="c_det"):
        triton_ce.triton_quad_rbf_cross_entropy(
            h.detach(), q.detach(), torch.randn(5, D), torch.zeros(N, dtype=torch.long)
        )
    # CPU fp32 gradcheck for the chunked fused_linear_logprob.
    N2, V2, D2 = 3, 5, 4
    h3 = torch.randn(N2, D2, dtype=torch.float32, requires_grad=True)
    w3 = torch.randn(V2, D2, dtype=torch.float32, requires_grad=True)
    b3 = torch.randn(V2, dtype=torch.float32, requires_grad=True)
    q3 = torch.randn(N2, D2, dtype=torch.float32, requires_grad=True)
    c3 = torch.tensor(0.13, dtype=torch.float32, requires_grad=True)
    t3 = torch.tensor([1, -100, 3])
    gl = torch.randn(N2)
    ge = torch.randn(N2)
    def fn(h_, w_, b_, q_, c_):
        lp_, ent_ = losses.fused_linear_logprob(
            h_, w_, t3, bias=b_, quad_hidden=q_, c_det=c_,
            temperature=1.3, return_entropy=True, backend="chunked", chunk_size=2,
        )
        return (lp_ * gl).sum() + (ent_ * ge).sum()
    assert torch.autograd.gradcheck(fn, (h3, w3, b3, q3, c3), eps=1e-3, atol=2e-3, rtol=2e-2)
    # bf16 head cast cache returns the cached tensor on repeated calls.
    fp32_w = torch.randn(32, 4)
    c1 = triton_ce._cast_weight_mm_cached(fp32_w, torch.bfloat16)
    c2 = triton_ce._cast_weight_mm_cached(fp32_w, torch.bfloat16)
    assert c1 is c2 and c1.dtype == torch.bfloat16


def test_choose_split_v_wave_balance_and_pruner_reg_limit():
    assert triton_ce._choose_split_v(65536, 248320, num_sms=188) == 1
    assert triton_ce._choose_split_v(2048, 248320, num_sms=188) >= 2
    assert triton_ce._choose_split_v(8192, 248320, num_sms=188) >= 2
    assert triton_ce._choose_split_v(1024, 512, num_sms=188) == 1
    sv = triton_ce._choose_split_v(32768, 248320, num_sms=188)
    assert 1 < sv <= 8
    assert 248320 // sv >= 512
    assert triton_ce._PTXAS_MAX_REGS == 255.0
    regs = triton_ce._estimate_ce_acc_regs(
        64, 128, 4, n_acc=1, d_pad=64, is_dw=True, is_quad=True
    )
    assert 128.0 < regs <= triton_ce._PTXAS_MAX_REGS
    n_ctas, is_persistent = triton_ce.wave_balanced_dw_grid(
        248320, 256, num_sms=188, persistent=True, max_ctas_per_sm=2
    )
    assert is_persistent is True and n_ctas == 376


# ---------------------------------------------------------------------------
# train_kd: resume provenance, GKD parity, SDPA triton mapping
# ---------------------------------------------------------------------------


def test_train_kd_resume_provenance_guard(tmp_path: Path):
    import train_kd

    ckpt_a = tmp_path / "student_a.pt"
    ckpt_b = tmp_path / "student_b.pt"
    ckpt_a.write_bytes(b"weights-a")
    ckpt_b.write_bytes(b"weights-b")
    args_a = train_kd.parse_args(
        ["--student-ckpt", str(ckpt_a), "--out-dir", str(tmp_path / "o"),
         "--resume", "auto", "--device", "cpu"]
    )
    prov_a = train_kd._compute_source_provenance(args_a)
    train_kd._validate_resume_provenance({"source_provenance": prov_a}, args_a, "x")
    with pytest.raises(ValueError, match="unmarked"):
        train_kd._validate_resume_provenance({}, args_a, "x")
    args_b = train_kd.parse_args(
        ["--student-ckpt", str(ckpt_b), "--out-dir", str(tmp_path / "o"),
         "--resume", "auto", "--device", "cpu"]
    )
    with pytest.raises(ValueError, match="mismatch"):
        train_kd._validate_resume_provenance({"source_provenance": prov_a}, args_b, "x")
    assert prov_a["student_ckpt_sha256"] != train_kd._compute_source_provenance(args_b)["student_ckpt_sha256"]
    # --sdpa-backend triton is accepted and mapped to use_triton_attn + auto.
    args_sdpa = train_kd.parse_args(["--sdpa-backend", "triton"])
    assert args_sdpa.sdpa_backend == "triton"
    assert args_sdpa.use_triton_attn is False  # mapped during train_kd init


def test_train_kd_gkd_offpolicy_cap_and_shared_prompt_stream(tmp_path: Path):
    import train_kd

    # Off-policy completions honor max_new_tokens.
    x, y, km = train_kd.generate_on_policy_gkd_batch(
        None,
        [([5, 6, 7], [8, 9, 10, 11, 12])],
        seq_len=12,
        max_new_tokens=2,
        num_loops=1,
        device=torch.device("cpu"),
        pad_token_id=0,
        eos_token_ids={0},
        on_policy=False,
    )
    assert int(km.sum().item()) == 2
    assert int((y[km] != -100).sum().item()) == 2

    class _Tok:
        pad_token_id = 0
        eos_token_id = 1
        unk_token_id = None
        def convert_tokens_to_ids(self, tok):
            return {"<|im_start|>": 2, "<|im_end|>": 3, "<|endoftext|>": 0}.get(tok, -1)
        def encode(self, text, add_special_tokens=False):
            return [10 + (ord(ch) % 20) for ch in text]

    tok = _Tok()
    prompts = tmp_path / "prompts.jsonl"
    rows = [
        {"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]},
        {"raw_prompt": "Q", "raw_completion": "A"},
        {"unrelated": 1},
    ]
    prompts.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    stream = train_kd.GKDPromptStream(str(prompts), tokenizer=tok, seed=1, vocab_size=64)
    assert len(stream._items) == 2
    assert stream.skipped_rows == 1
    assert sum(stream.skipped_reasons.values()) == 1
    first_prompt, first_comp = stream._items[0]
    assert first_prompt[0] == 2  # ChatML <|im_start|> header start
    assert len(first_prompt) > 4
    assert first_comp and first_comp[-1] == 3
    # default GKD real-token budget is 3M, not the 2B pretrain default
    args_gkd = train_kd.parse_args(["--on-policy-gkd", "--gkd-prompts", str(prompts)])
    assert args_gkd.max_tokens == 3_000_000
    args_alias = train_kd.parse_args(
        ["--on-policy-gkd", "--gkd-prompts", str(prompts), "--gkd-alpha", "0.4",
         "--gkd-top-k", "8", "--gkd-teacher-model", "m"]
    )
    assert args_alias.alpha == pytest.approx(0.4)
    assert args_alias.top_k == 8
    assert args_alias.teacher_vllm_model == "m"


def test_extract_sft_truncation_parity_and_supervised_budget(tmp_path: Path):
    import numpy as np
    import extract_teacher_logits as etl
    from config import QWEN_IM_END_TOKEN_ID, QWEN_IM_START_TOKEN_ID
    import train_sft

    class _Tok:
        pad_token_id = 0
        eos_token_id = 0
        unk_token_id = None
        def convert_tokens_to_ids(self, tok):
            return {
                "<|im_start|>": QWEN_IM_START_TOKEN_ID,
                "<|im_end|>": QWEN_IM_END_TOKEN_ID,
                "<|endoftext|>": 0,
            }.get(tok, -1)
        def encode(self, text, add_special_tokens=False):
            if text == "\n":
                return [6]
            return [10 + (ord(ch) % 50) for ch in text]

    tok = _Tok()
    long_rec = {
        "messages": [
            {"role": "user", "content": "u" * 12},
            {"role": "user", "content": "v" * 12},
            {"role": "assistant", "content": "a" * 12},
        ]
    }
    seq_len = 16
    ids, mask = train_sft.encode_sft_record(long_rec, tok, assistant_only=True)
    first_role = "user"
    t_ids, t_mask = train_sft._truncate_sft_conversation(
        ids, mask, seq_len + 1,
        train_sft._resolve_special_id(tok, "<|im_start|>", QWEN_IM_START_TOKEN_ID),
        im_end_id=train_sft._resolve_special_id(tok, "<|im_end|>", QWEN_IM_END_TOKEN_ID),
        newline_ids=[6],
        first_turn_role=first_role,
    )
    x, y = etl.sft_record_to_xy(
        long_rec, tok, seq_len, assistant_only=True, ignore_index=-100,
        pad_id=0, vocab_size=250000,
    )
    exp_x = [int(t) for t in t_ids[:seq_len]]
    assert x[: len(exp_x)].tolist() == exp_x
    n_t = min(len(t_ids) - 1, seq_len)
    exp_y = [-100] * seq_len
    for i in range(n_t):
        if t_mask[i + 1]:
            exp_y[i] = int(t_ids[i + 1])
    assert y.tolist() == exp_y

    # Supervised-token budget (not padded positions) for --sft-jsonl extraction.
    recs = [
        {"messages": [
            {"role": "user", "content": "q" * 3},
            {"role": "assistant", "content": "a" * 2},
        ]}
        for _ in range(3)
    ]
    jsonl = tmp_path / "sft.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    X0, Y0 = etl.sft_record_to_xy(recs[0], tok, seq_len, pad_id=0, vocab_size=250000)
    sup_per_row = int((Y0 != -100).sum())
    assert sup_per_row > 0

    class _Ex:
        def __init__(self):
            self.calls = 0
        def extract_batch(self, input_ids, *, top_k=4, stride=1, target_ids=None,
                          force_include_gold=False, return_logz=False, logz_temperature=1.0):
            self.calls += 1
            B, T = input_ids.shape
            return (
                np.zeros((B, T, top_k), dtype=np.int32),
                np.zeros((B, T, top_k), dtype=np.float16),
            )
        def close(self):
            return None

    ex = _Ex()
    summary = etl.extract_shards(
        ex, [], tmp_path / "out", teacher="tiny", vocab_size=250000,
        seq_len=seq_len, batch_size=2, top_k=4, stride=1,
        max_tokens=sup_per_row, resume=False,
        sft_jsonl=jsonl, sft_tokenizer=tok, sft_seqs_per_shard=10,
    )
    assert summary["total_supervised_tokens"] <= sup_per_row
    assert summary["total_tokens"] > summary["total_supervised_tokens"]


# ---------------------------------------------------------------------------
# jax_pretrain: TPU P0 grads_finite + ce_n_exits + tiled attention defaults
# ---------------------------------------------------------------------------


def test_tpu_ce_n_exits_and_tiled_attention_defaults():
    jax = pytest.importorskip("jax")
    from jax_pretrain import model as jm
    from jax_pretrain.train_tpu import _resolve_ce_n_exits

    assert _resolve_ce_n_exits("full", 4, 1) == 3
    assert _resolve_ce_n_exits("full", 8, 1) == 7
    assert _resolve_ce_n_exits("final_only", 4, 1) == 1
    assert _resolve_ce_n_exits("stochastic", 4, 1) == 1
    assert jm._resolve_tiled_attn_blocks(2048) == (128, 128)
    assert jm._resolve_tiled_attn_blocks(2048, 256, 512) == (256, 512)
    src = (REPO_ROOT / "jax_pretrain" / "train_tpu.py").read_text(encoding="utf-8")
    assert "max(1, R - r_min_sup)" in src
    assert "grads_finite" in src


def test_tpu_grads_finite_blocks_rollback_bypass(monkeypatch):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from config import get_preset_config
    from jax_pretrain import model as jm
    from jax_pretrain import optim as jo
    from jax_pretrain import train_tpu as jt

    cfg = get_preset_config(
        "looped_engram_100m_v4",
        vocab_size=64, dim=32, d_emb=8, n_heads=4, n_kv_heads=2, d_ff=64,
        max_seq_len=16, n_prelude_layers=1, n_core_layers=1, n_coda_layers=1,
        default_num_loops=1, max_loops=2, use_engram=False, engram_d_head=4,
        engram_2gram_primes=(17, 19, 23, 29), engram_3gram_primes=(31, 37, 41, 43),
        engram_dropout=0.0, eot_token_id=63, nope_layer_indices=(),
        engram_core_layer_idx=0, ce_chunk_size=8,
    )
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    tx, _ = jo.build_optimizer(cfg, params, optimizer_name="adamw", lr=1e-3, grad_clip_norm=1.0)
    opt_state = tx.init(params)
    sharding = jt._Sharding(params, shard_engram=False)
    opt_sharding = sharding.opt_state_sharding(opt_state)
    orig_vg = jax.value_and_grad

    def fake_vg(fn, has_aux=True):
        def wrapped(p, mb, key):
            if has_aux:
                loss, aux = fn(p, mb, key)
            else:
                loss, aux = fn(p, mb, key), {}
            grads = jax.tree_util.tree_map(lambda x: jnp.full_like(x, jnp.nan), p)
            return (loss, aux), grads
        return wrapped

    monkeypatch.setattr(jax, "value_and_grad", fake_vg)
    step = jt._make_train_step(
        cfg, tx, grad_accum=1, compute_dtype=jnp.float32, remat_core=False,
        deep_supervision="final_only", ce_chunk_size=cfg.ce_chunk_size,
        num_loops=1, sharding=sharding, opt_sharding_tree=opt_sharding,
    )
    rng = __import__("numpy").random.default_rng(3)
    x = jnp.asarray(rng.integers(0, 64, size=(2, 16), dtype="int32"))
    y = jnp.asarray(rng.integers(0, 64, size=(2, 16), dtype="int32"))
    mb = {
        "input_ids": jax.device_put(x, sharding.data),
        "target_ids": jax.device_put(y, sharding.data),
    }
    key = jax.device_put(jax.random.PRNGKey(5), sharding.replicated)
    params_d = sharding.put_params(jax.tree_util.tree_map(lambda v: jnp.array(v), params))
    opt_d = sharding.put_opt_state(
        jax.tree_util.tree_map(lambda v: jnp.array(v), opt_state), opt_sharding
    )
    params_before = jax.device_get(params_d)
    opt_before = jax.device_get(opt_d)
    new_p, new_opt, _, m = step(params_d, opt_d, key, mb, want_grad_norm=False)
    assert bool(m["grads_finite"]) is False
    assert bool(m["finite"]) is False
    assert float(m["grad_norm"]) == 0.0
    for k in params:
        assert __import__("numpy").array_equal(jax.device_get(new_p[k]), params_before[k])
    # optimizer state must be rolled back too
    np = __import__("numpy")
    for x, y in zip(jax.tree_util.tree_leaves(jax.device_get(new_opt)), jax.tree_util.tree_leaves(opt_before)):
        assert np.array_equal(x, y)
    monkeypatch.setattr(jax, "value_and_grad", orig_vg)
