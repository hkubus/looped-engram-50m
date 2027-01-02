"""CPU unit tests for v3.2 kernel cache, eval precision, optimizer routing, and extractor fixes.

Covers:
  - fused-AdamW `_w_mut_counter` cache invalidation in triton_kd.py, triton_ce.py, fp8_utils.py
  - bf16 eval keeps fp32 master weights/buffers (RoPE etc.) instead of blanket `.to(bf16)`
  - optim.py routing for `.delta_erasure_logit` and `emb_proj_out.weight`
  - eval_reasoning.py strict bool/yes-no markdown parsing and strict `#### <num>` extraction
  - eval_mc.py `truncated_fraction` denominator (pairs by pairs, items by items)
  - model.py `set_sdpa_backend` syncs `use_triton_attn`
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import chat
import eval_mc
import eval_reasoning as er
import fp8_utils
import optim
import triton_ce
import triton_kd
from config import get_preset_config
from model import GQAAttention, build_model
from sparse_adamw import bump_weight_mutation_counter_


_TINY_CFG_OVERRIDES = dict(
    vocab_size=128,
    d_emb=16,
    dim=32,
    n_heads=4,
    n_kv_heads=2,
    d_ff=64,
    max_seq_len=64,
    n_prelude_layers=1,
    n_core_layers=2,
    n_coda_layers=1,
    default_num_loops=2,
    max_loops=4,
    use_engram=False,
    use_fused_ops=False,
)


def _tiny_model(**extra):
    overrides = {**_TINY_CFG_OVERRIDES, **extra}
    cfg = get_preset_config("looped_50m", **overrides)
    return build_model(cfg, load_canon_from_tokenizer=False), cfg


def _fused_adamw_step_without_version_bump(param: nn.Parameter) -> None:
    """Run a CPU fused AdamW step and assert Tensor._version stayed unchanged."""
    ver_before = int(param._version)
    param.grad = torch.randn_like(param)
    torch.optim.AdamW([param], lr=0.1, fused=True).step()
    assert int(param._version) == ver_before


# ---------------------------------------------------------------------------
# 1. Stale _version-only weight caches under fused AdamW (_w_mut_counter)
# ---------------------------------------------------------------------------


def test_triton_kd_cache_invalidates_on_fused_adamw_mut_counter():
    torch.manual_seed(0)
    w = nn.Parameter(torch.randn(8, 4, dtype=torch.float32))
    w_mm0, w2_0 = triton_kd._get_cached_w_mm_and_w2_mean(
        w, torch.bfloat16, True, torch.device("cpu")
    )
    assert torch.equal(w_mm0, w.to(torch.bfloat16))
    assert w2_0 is not None

    _fused_adamw_step_without_version_bump(w)
    # Without the explicit counter the cache would still serve the stale copy.
    bump_weight_mutation_counter_(w)
    w_mm1, w2_1 = triton_kd._get_cached_w_mm_and_w2_mean(
        w, torch.bfloat16, True, torch.device("cpu")
    )
    assert not torch.equal(w_mm0, w_mm1)
    assert torch.equal(w_mm1, w.to(torch.bfloat16))
    w_f = w_mm1.float()
    torch.testing.assert_close(w2_1, (w_f * w_f).mean(dim=0))


def test_triton_ce_head_cast_cache_invalidates_on_mut_counter():
    torch.manual_seed(1)
    w = nn.Parameter(torch.randn(8, 4, dtype=torch.float32))
    c0 = triton_ce._cast_weight_mm_cached(w, torch.bfloat16)
    assert torch.equal(c0, w.to(torch.bfloat16))

    _fused_adamw_step_without_version_bump(w)
    bump_weight_mutation_counter_(w)
    c1 = triton_ce._cast_weight_mm_cached(w, torch.bfloat16)
    assert not torch.equal(c0, c1)
    assert torch.equal(c1, w.to(torch.bfloat16))


def test_triton_ce_quad_w2_mean_cache_invalidates_on_mut_counter():
    torch.manual_seed(2)
    w = nn.Parameter(torch.randn(8, 4, dtype=torch.float32))
    q0 = triton_ce._quad_w2_mean(w, torch.bfloat16, torch.device("cpu"))

    _fused_adamw_step_without_version_bump(w)
    bump_weight_mutation_counter_(w)
    q1 = triton_ce._quad_w2_mean(w, torch.bfloat16, torch.device("cpu"))
    assert not torch.equal(q0, q1)
    expected = (w.to(torch.bfloat16).float() ** 2).mean(dim=0)
    torch.testing.assert_close(q1, expected)


def test_fp8_cached_linear_detects_fused_adamw_mutation():
    torch.manual_seed(3)
    mod = fp8_utils.NativeCachedFP8Linear(
        8, 6, bias=True, device="cpu", dtype=torch.float32
    )
    mod.refresh_cache()
    assert not mod.is_cache_stale()
    p = mod.weight

    _fused_adamw_step_without_version_bump(p)
    # Root cause: _version did not move, so version-only staleness is blind here.
    assert not mod.is_cache_stale()
    bump_weight_mutation_counter_(p)
    assert mod.is_cache_stale()
    with pytest.raises(RuntimeError, match="stale"):
        fp8_utils._check_fp8_cache_fresh_in_op(mod._w_e4m3, p)

    mod.refresh_cache()
    assert not mod.is_cache_stale()
    fp8_utils._check_fp8_cache_fresh_in_op(mod._w_e4m3, p)


# ---------------------------------------------------------------------------
# 2. Train-vs-eval bf16 precision: keep fp32 masters/buffers, use autocast
# ---------------------------------------------------------------------------


def test_chat_bf16_load_keeps_fp32_rope_buffers(tmp_path):
    model, cfg = _tiny_model()
    model.eval()
    ckpt = tmp_path / "ckpt.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "step": 1,
        },
        ckpt,
    )
    loaded, loaded_cfg, info = chat.load_checkpoint(
        ckpt, device_arg="cpu", dtype_arg="bf16"
    )
    assert info["dtype"] == "bfloat16"
    assert loaded_cfg.to_dict() == cfg.to_dict()

    # All params/buffers stay fp32 so RoPE/scalars/norms are not truncated.
    assert {p.dtype for p in loaded.parameters()} == {torch.float32}
    assert {b.dtype for b in loaded.buffers()} == {torch.float32}
    for name in ("inv_freq", "cos_cached", "sin_cached"):
        buf = getattr(loaded.rope, name)
        assert buf.dtype == torch.float32, f"rope.{name} was cast to {buf.dtype}"
        assert torch.equal(buf, getattr(model.rope, name))

    # Demonstrate why blanket .to(bf16) was corrupting: it truncates these buffers.
    bf16_clone = copy.deepcopy(model).to(dtype=torch.bfloat16)
    assert bf16_clone.rope.cos_cached.dtype == torch.bfloat16
    max_err = (
        bf16_clone.rope.cos_cached.float() - model.rope.cos_cached.float()
    ).abs().max().item()
    assert max_err > 0.0

    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        y_ref = model(x, num_loops=2).logits
        y_loaded = loaded(x, num_loops=2).logits
    torch.testing.assert_close(y_loaded, y_ref, atol=0.0, rtol=0.0)


def test_chat_make_autocast_ctx_bf16_cuda_without_casting_weights():
    ctx = chat._make_autocast_ctx(torch.device("cuda"), torch.bfloat16)
    assert ctx.func is torch.amp.autocast
    assert ctx.keywords == {"device_type": "cuda", "dtype": torch.bfloat16}
    assert chat._make_autocast_ctx(torch.device("cpu"), torch.bfloat16) is chat.nullcontext


def test_eval_maybe_precast_keeps_fp32_for_bf16_but_preserves_fp16():
    assert er._maybe_precast_model_for_amp is eval_mc._maybe_precast_model_for_amp

    class _Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)
            self.register_buffer("cos_cached", torch.linspace(0.0, 1.0, 8))

    m = _Tiny()
    eval_mc._maybe_precast_model_for_amp(m, True, torch.bfloat16)
    assert all(p.dtype == torch.float32 for p in m.parameters())
    assert m.cos_cached.dtype == torch.float32

    eval_mc._maybe_precast_model_for_amp(m, False, torch.bfloat16)
    assert all(p.dtype == torch.float32 for p in m.parameters())

    # fp16 behavior is preserved (existing pre-cast path).
    eval_mc._maybe_precast_model_for_amp(m, True, torch.float16)
    assert all(p.dtype == torch.float16 for p in m.parameters())
    assert m.cos_cached.dtype == torch.float16


# ---------------------------------------------------------------------------
# 3. optim.py LR-mult routing omissions
# ---------------------------------------------------------------------------


class _RoutingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(16, 4)
        self.vocab_bias = nn.Parameter(torch.zeros(16))
        self.emb_proj_in = nn.Linear(4, 4, bias=False)
        self.emb_proj_out = nn.Linear(4, 4, bias=False)
        self.emb_proj_out_quad = nn.Linear(4, 4, bias=False)
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].delta_erasure_logit = nn.Parameter(torch.zeros(4))
        self.blocks[0].delta_loop_scale = nn.Parameter(torch.ones(4))
        self.blocks[0].attn = nn.Module()
        self.blocks[0].attn.weight = nn.Parameter(torch.randn(4, 4))


def test_optim_routing_includes_delta_erasure_logit_and_emb_proj_out():
    assert optim._is_loop_ctrl_param("blocks.0.delta_erasure_logit") is True
    assert optim._is_loop_ctrl_param("delta_erasure_logit") is True
    assert optim._is_embed_proj_param("emb_proj_out.weight") is True

    model = _RoutingModel()
    lr = 1e-3
    opt = optim.build_optimizer(
        model,
        optimizer_name="adamw",
        lr=lr,
        weight_decay=0.1,
        embed_lr_mult=0.15,
        loop_ctrl_lr_mult=0.25,
    )
    group_of = {}
    for g in opt.param_groups:
        for p in g["params"]:
            group_of[id(p)] = g

    out_g = group_of[id(model.emb_proj_out.weight)]
    assert out_g["name"] == "embed_decay"
    assert out_g["lr"] == pytest.approx(lr * 0.15)
    assert out_g["weight_decay"] == pytest.approx(0.1)
    for p in (model.emb_proj_in.weight, model.emb_proj_out_quad.weight):
        assert group_of[id(p)]["name"] == "embed_decay"

    erase_g = group_of[id(model.blocks[0].delta_erasure_logit)]
    assert erase_g["name"] == "loop_ctrl"
    assert erase_g["lr"] == pytest.approx(lr * 0.25)
    assert erase_g["weight_decay"] == pytest.approx(0.0)
    assert group_of[id(model.blocks[0].delta_loop_scale)]["name"] == "loop_ctrl"
    assert group_of[id(model.blocks[0].attn.weight)]["name"] == "backbone_decay"


# ---------------------------------------------------------------------------
# 4. eval_reasoning.py strict extractors + eval_mc.py truncated_fraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line,expected",
    [
        ("**True.**", "True"),
        ("**False.**", "False"),
        ("**True**", "True"),
        ("True.", "True"),
        ("The answer is **True.**", "True"),
    ],
)
def test_strict_bool_line_markdown_wrapped(line, expected):
    assert er._strict_bool_line(line) == expected
    assert er.extract_bool_answer(line) == expected


@pytest.mark.parametrize(
    "line,expected",
    [
        ("**Yes.**", "Yes"),
        ("**No.**", "No"),
        ("**Yes**", "Yes"),
        ("Yes.", "Yes"),
        ("The answer is **Yes.**", "Yes"),
    ],
)
def test_strict_yes_no_line_markdown_wrapped(line, expected):
    assert er._strict_yes_no_line(line) == expected
    assert er.extract_yes_no_answer(line) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("work\n#### 42", "42"),
        ("So she has 18 eggs.\n#### 18", "18"),
        ("#### $1,000.00", "1000"),
        ("#### '42'.", "42"),
        ("#### 27.0", "27"),
        ("#### 1e2", "100"),
        (r"#### \frac{1}{2}", "0.5"),
        ("#### 1e999999", None),
        ("work\n#### 42\nActually 999", None),
        ("#### 42\n#### 43", None),
        ("#### 42\n#### 42", None),
        ("#### 42 #### 43", None),
        ("#### 42 apples", None),
        ("#### 42\n  ", "42"),
    ],
)
def test_strict_hash_numeric_extraction(text, expected):
    assert er.extract_numeric_answer(text) == expected


def test_non_hash_numeric_fallbacks_still_work():
    assert er.extract_numeric_answer("The answer is 42.\nNote: 3 apples") == "42"
    assert er.extract_numeric_answer("First 5 apples, then 3 more. Final answer is 8") == "8"
    assert er.extract_numeric_answer(r"Therefore the answer is \boxed{1,234.0}") == "1234"


def test_eval_mc_summary_truncated_fraction_uses_denominator(monkeypatch):
    cfg = SimpleNamespace(
        variant="test",
        is_looped=False,
        default_num_loops=1,
        max_seq_len=64,
        tokenizer_name="fake",
    )
    tok = SimpleNamespace(
        bos_token_id=None,
        convert_tokens_to_ids=lambda t: -1,
        unk_token_id=None,
    )
    monkeypatch.setattr(eval_mc, "load_model_from_checkpoint", lambda p, d: (object(), cfg))
    monkeypatch.setattr(eval_mc, "load_qwen_tokenizer", lambda name: tok)
    monkeypatch.setattr(
        eval_mc,
        "count_parameters",
        lambda m: {"backbone_params": 1, "engram_params": 0, "total_params": 1},
    )
    monkeypatch.setattr(eval_mc, "load_mc_task", lambda task, limit=None, bundle_dir=None: [object()])
    monkeypatch.setattr(eval_mc, "_repo_sha", lambda: "deadbeef")

    def fake_eval_task(*args, **kwargs):
        # 2 items x 4 choices = 8 pairs, 4 truncated pairs -> fraction 0.5.
        # (Old pairs/items division produced 4/2 = 2.0.)
        return {
            "task": "piqa",
            "n": 2,
            "acc": 0.5,
            "acc_norm": 0.5,
            "seconds": 0.1,
            "truncated_count": 4,
            "truncated_denominator": 8,
            "unscored_count": 0,
            "items_fully_unscored": 0,
            "bos_mode": kwargs.get("bos_mode", "off"),
            "bos_effective": False,
            "loopcd_adaptive_requested": False,
            "loopcd_adaptive_effective": False,
        }

    monkeypatch.setattr(eval_mc, "evaluate_task", fake_eval_task)
    summary = eval_mc.main(["--checkpoint", "fake.pt", "--tasks", "piqa", "--bos", "off"])
    assert summary["truncated_count"] == 4
    assert summary["truncated_fraction"] == pytest.approx(0.5)


def test_eval_mc_ensemble_reports_pair_denominator():
    run = {
        "num_loops": 4,
        "acc": 0.5,
        "acc_norm": 0.5,
        "seconds": 0.1,
        "truncated_count": 0,
        "unscored_count": 0,
        "bos_mode": "off",
        "bos_effective": False,
        "preds": [
            {
                "idx": 0,
                "gold": 0,
                "pred": 0,
                "pred_norm": 0,
                "correct": True,
                "correct_norm": True,
                "loglikelihoods": [-1.0, -2.0, -3.0],
                "loglikelihoods_norm": [-1.0, -2.0, -3.0],
                "scored_choices": [True, True, True],
                "truncated_choices": [False, False, False],
            }
        ],
    }
    res, _ = eval_mc.ensemble_combine_task_preds("piqa", [run], mode="prob")
    assert res["truncated_denominator"] == 3


# ---------------------------------------------------------------------------
# 5. model.py set_sdpa_backend keeps use_triton_attn in sync
# ---------------------------------------------------------------------------


def test_set_sdpa_backend_syncs_use_triton_attn():
    model, cfg = _tiny_model(use_triton_attn=False)
    attns = [m for m in model.modules() if isinstance(m, GQAAttention)]
    assert attns
    model.set_sdpa_backend("triton")
    assert cfg.sdpa_backend == "triton"
    assert all(m.sdpa_backend == "triton" and m.use_triton_attn for m in attns)

    model.set_sdpa_backend("auto")
    assert cfg.sdpa_backend == "auto"
    assert all(m.sdpa_backend == "auto" and not m.use_triton_attn for m in attns)

    model2, _ = _tiny_model(use_triton_attn=True)
    attns2 = [m for m in model2.modules() if isinstance(m, GQAAttention)]
    model2.set_sdpa_backend("auto")
    assert all(m.use_triton_attn for m in attns2)
