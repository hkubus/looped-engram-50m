"""Regression tests for the 2026-12-29 full-audit non-JAX P1 and high-impact P2 fixes."""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import chat
import eval_mc
import eval_reasoning
import extract_teacher_logits as etl
import fused_ops
import logit_shards as ls
import model as model_mod
import prepare_sft_reasoning as psr
import reasoning_tasks as rt
import train
import train_grpo
import triton_ce
from config import ModelConfig
from engram import EngramTableV4
from model import LoopedKVCache, LoopedTransformer
import scripts.generate_rft_rollouts as rft
import scripts.merge_wise_ft as merge_wise_ft
import scripts.prepare_stage3_sft as p3


def _tiny_v4_model(
    *,
    vocab_size: int = 320,
    eot_token_id: int | None = 250,
    z_loss_weight: float = 0.0,
) -> LoopedTransformer:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=vocab_size,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=64,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=4,
        use_engram=True,
        engram_version=4,
        engram_d_head=8,
        engram_2gram_primes=(53,),
        engram_3gram_primes=(59,),
        engram_conv_kernel=4,
        engram_core_layer_idx=0,
        eot_token_id=eot_token_id,
        z_loss_weight=z_loss_weight,
        use_fused_ops=False,
        use_quad_rbf_head=False,
    )
    m = LoopedTransformer(cfg)
    m.eval()
    return m


# ---------------------------------------------------------------------------
# P1-01 & P1-02: Engram V4 cached decode EOT masking and T=1 initial history
# ---------------------------------------------------------------------------


def test_p1_01_engram_v4_cached_decode_eot_masking_matches_full_forward():
    m = _tiny_v4_model(eot_token_id=250)
    ids = torch.tensor([[10, 20, 250, 30, 40, 50]], dtype=torch.long)

    with torch.no_grad():
        full_logits = m(ids, num_loops=2, return_logits=True).logits

        # Split right at EOT: [0:3] + [3:6]
        cache1 = LoopedKVCache()
        o1a = m(ids[:, :3], num_loops=2, past_key_values=cache1, use_cache=True, return_logits=True).logits
        assert torch.equal(cache1.engram_canon_history, torch.zeros((1, 2), dtype=torch.long))
        o1b = m(ids[:, 3:], num_loops=2, past_key_values=cache1, use_cache=True, return_logits=True).logits
        split_at_eot = torch.cat([o1a, o1b], dim=1)
        assert (split_at_eot - full_logits).abs().max().item() < 1e-5

        # Split one token after EOT: [0:4] + [4:6]
        cache2 = LoopedKVCache()
        o2a = m(ids[:, :4], num_loops=2, past_key_values=cache2, use_cache=True, return_logits=True).logits
        assert int(cache2.engram_canon_history[0, 0].item()) == 0
        o2b = m(ids[:, 4:], num_loops=2, past_key_values=cache2, use_cache=True, return_logits=True).logits
        split_after_eot = torch.cat([o2a, o2b], dim=1)
        assert (split_after_eot - full_logits).abs().max().item() < 1e-5

        # Token-by-token incremental decode across EOT
        cache3 = LoopedKVCache()
        step_outs = [
            m(ids[:, t : t + 1], num_loops=2, past_key_values=cache3, use_cache=True, return_logits=True).logits
            for t in range(ids.shape[1])
        ]
        step_logits = torch.cat(step_outs, dim=1)
        assert (step_logits - full_logits).abs().max().item() < 1e-5


def test_p1_02_engram_v4_cached_decode_single_token_first_chunk_preserves_2gram():
    m = _tiny_v4_model(eot_token_id=250)
    ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)

    with torch.no_grad():
        full_logits = m(ids, num_loops=2, return_logits=True).logits

        cache = LoopedKVCache()
        o_first = m(ids[:, :1], num_loops=2, past_key_values=cache, use_cache=True, return_logits=True).logits
        assert cache.engram_canon_history is not None
        assert cache.engram_canon_history.shape == (1, 2)
        assert int(cache.engram_canon_history[0, 0].item()) == 0
        o_rest = m(ids[:, 1:], num_loops=2, past_key_values=cache, use_cache=True, return_logits=True).logits
        cat_logits = torch.cat([o_first, o_rest], dim=1)
        assert (cat_logits - full_logits).abs().max().item() < 1e-5

        # Direct EngramTableV4 call with 1-wide prev_canon also left-pads cleanly
        eng = m.engram_table
        assert isinstance(eng, EngramTableV4)
        full_eng = eng(ids)
        prev_1 = eng.canon_table[ids[:, :1]]
        part_eng = eng(ids[:, 1:], prev_canon=prev_1)
        assert (part_eng - full_eng[:, 1:]).abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# P1-03: EngramTableV4 routes through CPU offload hook & promotes fp16->fp32
# ---------------------------------------------------------------------------


def test_p1_03_engram_v4_uses_cache_helper_and_cpu_offload_promotion(monkeypatch):
    m = _tiny_v4_model(eot_token_id=250)
    assert isinstance(m.engram_table, EngramTableV4)
    assert chat._engram_table_device(m.engram_table) == torch.device("cpu")

    # 1. Verify LoopedTransformer routes EngramTableV4 through _engram_table_forward_with_cache.
    calls: list[tuple[type, bool]] = []
    orig = model_mod._engram_table_forward_with_cache

    def _spy(table, input_ids, cache=None, eot_token_id=None, valid_mask=None):
        calls.append((type(table), cache is not None))
        return orig(table, input_ids, cache=cache, eot_token_id=eot_token_id, valid_mask=valid_mask)

    monkeypatch.setattr(model_mod, "_engram_table_forward_with_cache", _spy)
    ids = torch.tensor([[10, 20, 30]], dtype=torch.long)
    with torch.no_grad():
        m(ids, num_loops=2, past_key_values=LoopedKVCache(), use_cache=True, return_logits=True)
    assert calls == [(EngramTableV4, True)]

    # 2. Verify _move_model_with_engram_placement promotes engram_uni & engram_hash fp16->fp32
    #    on CPU offload and installs the offload hook without crashing on v4 tables.
    m.engram_table.engram_uni.to(dtype=torch.float16)
    m.engram_table.engram_hash.to(dtype=torch.float16)
    monkeypatch.setattr(m, "to", lambda *a, **kw: m)
    monkeypatch.setattr(m.engram_table, "to", lambda *a, **kw: m.engram_table)
    monkeypatch.setattr(model_mod, "_engram_table_forward_with_cache", orig)
    monkeypatch.setattr(model_mod, "_chat_engram_offload_wrapped", False, raising=False)
    eff = chat._move_model_with_engram_placement(
        m, torch.device("cuda", 0), torch.float16, engram_device_arg="cpu"
    )
    assert eff == "cpu"
    assert m.engram_table.engram_uni.weight.dtype == torch.float32
    assert m.engram_table.engram_hash.weight.dtype == torch.float32
    assert getattr(model_mod, "_chat_engram_offload_wrapped", False) is True
    # Calling forward through the installed wrapper on CPU still succeeds for v4.
    with torch.no_grad():
        out = m(ids, num_loops=2, past_key_values=LoopedKVCache(), use_cache=True, return_logits=True)
    assert torch.isfinite(out.logits).all()


# ---------------------------------------------------------------------------
# P1-04 & P2-073: eval_mc --val-data LoopCD-Logits & pure NLL (no z-loss)
# ---------------------------------------------------------------------------


def test_p1_04_and_p2_073_val_data_loop_scaling_loopcd_logits_and_pure_nll(monkeypatch):
    m = _tiny_v4_model(vocab_size=128, eot_token_id=None, z_loss_weight=1e-4)
    torch.manual_seed(7)
    x = torch.randint(0, 128, (2, 8), dtype=torch.long)
    y = torch.randint(0, 128, (2, 8), dtype=torch.long)

    class _FakeStream:
        val_data = [(x, y)]

        def close(self):
            pass

    class _FakeTok:
        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(i) for i in ids)

    import data as data_mod

    monkeypatch.setattr(data_mod, "BinShardStream", lambda *a, **kw: _FakeStream())

    res_none = eval_mc.evaluate_loop_scaling(
        m,
        _FakeTok(),
        [4],
        torch.device("cpu"),
        max_seq_len=8,
        autocast_ctx=nullcontext,
        val_data="/fake/val",
        loopcd_mode="none",
    )
    res_logits = eval_mc.evaluate_loop_scaling(
        m,
        _FakeTok(),
        [4],
        torch.device("cpu"),
        max_seq_len=8,
        autocast_ctx=nullcontext,
        val_data="/fake/val",
        loopcd_mode="logits",
        loopcd_early_loop=2,
        loopcd_alpha=0.8,
        loopcd_beta=0.0,
    )
    # z_loss_weight must be restored after eval.
    assert m.cfg.z_loss_weight == pytest.approx(1e-4)

    with torch.no_grad():
        out_plain = m(x, targets=y, num_loops=4, return_logits=True)
        pure_nll_plain = F.cross_entropy(
            out_plain.logits.reshape(-1, 128).float(), y.reshape(-1)
        ).item()
        z_contaminated = float(out_plain.final_loss.item())

        out_lcd = m(
            x,
            targets=y,
            num_loops=4,
            return_logits=True,
            loopcd_mode="logits",
            loopcd_early_loop=2,
            loopcd_alpha=0.8,
            loopcd_beta=0.0,
        )
        pure_nll_lcd = F.cross_entropy(
            out_lcd.logits.reshape(-1, 128).float(), y.reshape(-1)
        ).item()

    # P2-073: pure NLL (not contaminated by z_loss)
    assert z_contaminated > pure_nll_plain + 1e-4
    assert res_none["val_loss_by_loop"]["4"] == pytest.approx(pure_nll_plain, abs=1e-5)

    # P1-04: LoopCD-Logits actually applies contrasted logits (not a silent no-op!)
    assert res_logits["val_loss_by_loop"]["4"] == pytest.approx(pure_nll_lcd, abs=1e-5)
    assert abs(res_logits["val_loss_by_loop"]["4"] - res_none["val_loss_by_loop"]["4"]) > 1e-4


# ---------------------------------------------------------------------------
# P1-05: has_dangerous_numerics prose word( and additive polynomials
# ---------------------------------------------------------------------------


def test_p1_05_has_dangerous_numerics_no_false_positives_and_preserves_guards(tmp_path):
    # Ordinary prose with parentheticals must not flip correct GRPO rollouts to 0.0
    rb_plain = rt.score_grpo_response("gsm8k", "So the answer is 11", "11")
    rb_dollars = rt.score_grpo_response("gsm8k", "So the answer (in dollars) is 11", "11")
    rb_opt = rt.score_grpo_response("gsm8k", "Option (B) 11", "11")
    assert rb_plain.correct is True and rb_plain.total == pytest.approx(1.0)
    assert rb_dollars.correct is True and rb_dollars.total == pytest.approx(1.0)
    assert rb_opt.correct is True and rb_opt.total == pytest.approx(1.0)

    # Additive / separate powers must be allowed
    for safe_expr in (
        "(x+1)^2 + (x-1)^2",
        "x^2 + y^2",
        "3x^2 - 2x^3 + 5",
        "2^3 + 3^2",
        "2^(-3) + 3^(-2)",
        "(x^2 + 1) + (y^2 + 1)",
        "So the answer (in dollars) is 11",
        "Option (B) 11",
        "sqrt(4)",
        "sin(x) + cos(x)",
        "\\left( x \\right)",
        "factorial(5)",
    ):
        assert rt.has_dangerous_numerics(safe_expr) is False, safe_expr

    # All DoS / nested-power / grouped-power / unary-signed-power / dangerous SymPy call guards must remain enforced
    for bad_expr in (
        "9**9**9",
        "2^3^4",
        "9**(9)**9",
        "9^(9)^9",
        "9^{9}^{9}",
        "(9)**(9)**(9)",
        "9**(10-1)**9",
        "9**(-9)**9",
        "9**+(9**9)",
        "9**-(9**9)",
        "9^+{9^9}",
        "9^-{9^9}",
        "(10**999)**999",
        "((2^10))^20",
        "9^{9^9}",
        "9**(9**9)",
        "2^{(3^4)}",
        "10**50000",
        "10**+(50000)",
        "1e999999",
        "1 e -100000",
        "factorial(1000)",
        "factorial (1000)",
        "500!",
        "binomial(200000,100000)",
        "binomial (200000, 100000)",
        "Pow (10, 1000000)",
        "pow (10, 1000000)",
        "factor (x**5000 - 1)",
        "Sum (k, (k, 1, 10**9))",
        "Matrix ([[1]*1000])",
        "Poly (x**10000)",
        "partitions (200000)",
        "factorial2 (200000)",
        "Integral (x**10000, x)",
        "Derivative (x**10000, x)",
        "sympify ('10**100000')",
        "parse_expr ('10**100000')",
        "range (10**9)",
        "gamma(500000)",
        "fibonacci(5000000)",
        "factorint(2**104729)",
        "summation(1, (n, 1, 10**9))",
        "customfunc(123)",
    ):
        assert rt.has_dangerous_numerics(bad_expr) is True, bad_expr

    # Valid MATH-500 polynomial target is no longer dropped by train_grpo.VerifiablePromptPool
    jl = tmp_path / "math.jsonl"
    jl.write_text(
        json.dumps({"task": "math500", "prompt": "Expand", "target": "(x+1)^2 + (x-1)^2"}) + "\n",
        encoding="utf-8",
    )
    pool = train_grpo.VerifiablePromptPool(prompt_jsonl=str(jl), jsonl_prob=1.0)
    assert len(pool.jsonl_prompts) == 1
    assert pool.jsonl_prompts[0].target == "(x+1)^2 + (x-1)^2"


# ---------------------------------------------------------------------------
# P1-07: extract_teacher_logits fails fast on unsupported vllm-logprobs flags
# ---------------------------------------------------------------------------


def test_p1_07_extract_teacher_logits_fails_fast_for_unsupported_flags(tmp_path, monkeypatch):
    shard = tmp_path / "s0.bin"
    np.arange(64, dtype=np.uint32).tofile(shard)
    out_dir = tmp_path / "out"

    # CLI main() with --backend vllm-logprobs and default-on --force-include-gold / --store-logz
    # must fail fast BEFORE instantiating VLLMPromptLogprobsExtractor.
    instantiated = {"called": False}

    def _boom(*a, **kw):
        instantiated["called"] = True
        raise AssertionError("Should not instantiate VLLMPromptLogprobsExtractor")

    monkeypatch.setattr(etl, "VLLMPromptLogprobsExtractor", _boom)
    with pytest.raises(ValueError, match="vllm-logprobs"):
        etl.main(["--backend", "vllm-logprobs", "--data-path", str(shard), "--out-dir", str(out_dir)])
    assert instantiated["called"] is False

    # extract_shards() also fails fast when an extractor lacks force_include_gold / return_logz.
    class _MinimalExtractor:
        def extract_batch(self, input_ids, *, top_k=4, stride=1):
            B, T = input_ids.shape
            return (
                np.zeros((B, T, top_k), dtype=np.int32),
                np.full((B, T, top_k), -1.0, dtype=np.float16),
            )

    with pytest.raises(ValueError, match="force-include-gold"):
        etl.extract_shards(
            _MinimalExtractor(),
            [shard],
            out_dir,
            teacher="t",
            vocab_size=128,
            seq_len=8,
            batch_size=2,
            top_k=4,
            force_include_gold=True,
            store_logz=False,
        )
    with pytest.raises(ValueError, match="store-logz"):
        etl.extract_shards(
            _MinimalExtractor(),
            [shard],
            out_dir,
            teacher="t",
            vocab_size=128,
            seq_len=8,
            batch_size=2,
            top_k=4,
            force_include_gold=False,
            store_logz=True,
        )
    # Explicit False for both flags succeeds cleanly.
    summary = etl.extract_shards(
        _MinimalExtractor(),
        [shard],
        out_dir,
        teacher="t",
        vocab_size=128,
        seq_len=8,
        batch_size=2,
        top_k=4,
        force_include_gold=False,
        store_logz=False,
    )
    assert summary["written_shards"] == 1


# ---------------------------------------------------------------------------
# P1-08 & P1-09: modal_extract_qwen4 remote resume & delete-before-PUT safety
# ---------------------------------------------------------------------------


def _import_modal_extract(monkeypatch):
    """Import scripts/modal_extract_qwen4.py with a minimal modal stub (no modal pkg required)."""
    fake_modal = types.ModuleType("modal")

    class _Chain:
        def __getattr__(self, _name):
            return lambda *a, **kw: self

    class _App:
        def __init__(self, _name):
            pass

        def function(self, *a, **kw):
            return lambda fn: fn

        def local_entrypoint(self, *a, **kw):
            return lambda fn: fn

    fake_modal.App = _App
    fake_modal.Volume = SimpleNamespace(from_name=lambda *a, **kw: _Chain())
    fake_modal.Image = SimpleNamespace(debian_slim=lambda *a, **kw: _Chain())
    fake_modal.Secret = SimpleNamespace(from_dict=lambda d: d)

    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    spec = importlib.util.spec_from_file_location(
        "modal_extract_qwen4_testmod", REPO_ROOT / "scripts" / "modal_extract_qwen4.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p1_08_modal_remote_resume_requires_manifest_verification_and_clean_names(monkeypatch):
    mod = _import_modal_extract(monkeypatch)
    assert mod._shard_output_name("a.bin.zst") == "a.logits.zst"
    assert mod._shard_output_name("b.bin") == "b.logits.zst"
    assert mod._shard_output_name("c.zst") == "c.logits.zst"
    assert mod._shard_output_name("custom_shard") == "custom_shard.logits.zst"

    good_sha = "a" * 64
    remote_logits = {
        "small_ok.logits.zst": 500_000,              # valid <= 2GB shard
        "unmanifested_big.logits.zst": 3_000_000_000,  # > 2GB but NOT in manifest
        "size_mismatch.logits.zst": 2_500_000_000,
        "wrong_teacher.logits.zst": 2_500_000_000,
        "bad_sha.logits.zst": 2_500_000_000,
        "truncated.logits.zst": 2_500_000_000,
    }
    remote_manifest = {
        "shards": [
            {
                "filename": "small_ok.logits.zst",
                "compressed_bytes": 500_000,
                "teacher": mod.MODEL_REPO,
                "top_k": 8,
                "stride": 1,
                "sha256": good_sha,
                "truncated": False,
            },
            {
                "filename": "size_mismatch.logits.zst",
                "compressed_bytes": 2_600_000_000,
                "teacher": mod.MODEL_REPO,
                "top_k": 8,
                "stride": 1,
                "sha256": good_sha,
            },
            {
                "filename": "wrong_teacher.logits.zst",
                "compressed_bytes": 2_500_000_000,
                "teacher": "other/teacher",
                "top_k": 8,
                "stride": 1,
                "sha256": good_sha,
            },
            {
                "filename": "bad_sha.logits.zst",
                "compressed_bytes": 2_500_000_000,
                "teacher": mod.MODEL_REPO,
                "top_k": 8,
                "stride": 1,
                "sha256": "not-a-sha",
            },
            {
                "filename": "truncated.logits.zst",
                "compressed_bytes": 2_500_000_000,
                "teacher": mod.MODEL_REPO,
                "top_k": 8,
                "stride": 1,
                "sha256": good_sha,
                "truncated": True,
            },
        ]
    }
    targets = [
        "small_ok.bin.zst",
        "unmanifested_big.bin.zst",
        "size_mismatch.bin.zst",
        "wrong_teacher.bin.zst",
        "bad_sha.bin.zst",
        "truncated.bin.zst",
    ]
    pending, skipped = mod._filter_pending_remote_shards(targets, remote_logits, remote_manifest)
    assert skipped == ["small_ok.bin.zst"]
    assert pending == [
        "unmanifested_big.bin.zst",
        "size_mismatch.bin.zst",
        "wrong_teacher.bin.zst",
        "bad_sha.bin.zst",
        "truncated.bin.zst",
    ]


def test_p1_09_modal_manifest_put_retry_does_not_reget_after_delete_and_backs_up(tmp_path, monkeypatch):
    mod = _import_modal_extract(monkeypatch)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)

    orig_manifest = {
        "manifest_version": 1,
        "num_shards": 1,
        "shards": [
            {
                "filename": "s0.logits.zst",
                "format_version": 2,
                "num_seqs": 10,
                "num_tokens": 20480,
                "compressed_bytes": 1000,
            }
        ],
    }
    state = {"remote": json.dumps(orig_manifest).encode("utf-8"), "put_attempts": 0, "events": []}

    class _Resp:
        def __init__(self, status: int, body: bytes = b""):
            self.status_code = status
            self._body = body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return json.loads(self._body.decode("utf-8"))

    def _fake_get(url, **kw):
        state["events"].append("GET")
        if state["remote"] is None:
            return _Resp(404)
        return _Resp(200, state["remote"])

    def _fake_delete(url, **kw):
        state["events"].append("DELETE")
        if state["remote"] is None:
            return _Resp(404)
        state["remote"] = None
        return _Resp(204)

    def _fake_put(url, data=None, **kw):
        state["events"].append("PUT")
        state["put_attempts"] += 1
        if state["put_attempts"] == 1:
            return _Resp(503)  # transient failure AFTER DELETE
        state["remote"] = data if isinstance(data, (bytes, bytearray)) else data.read()
        return _Resp(200)

    fake_requests = SimpleNamespace(get=_fake_get, delete=_fake_delete, put=_fake_put)
    monkeypatch.setitem(sys.modules, "requests", fake_requests)

    new_entry = {
        "filename": "s1.logits.zst",
        "format_version": 2,
        "num_seqs": 10,
        "num_tokens": 20480,
        "compressed_bytes": 2000,
    }
    backup_dir = tmp_path / "backups"
    result = mod._cp_merge_and_put_manifest(new_entry, "pw", max_retries=3, backup_dir=backup_dir)
    assert result["num_shards"] == 2
    assert [s["filename"] for s in result["shards"]] == ["s0.logits.zst", "s1.logits.zst"]
    # Exactly ONE initial GET before DELETE, then DELETE->PUT(503)->DELETE(404)->PUT(200)->GET(verify)
    assert state["events"] == ["GET", "DELETE", "PUT", "DELETE", "PUT", "GET"]
    backups = list(backup_dir.glob("manifest.pre_delete.*.json"))
    assert len(backups) == 1
    assert json.loads(backups[0].read_text(encoding="utf-8"))["num_shards"] == 1

    # Also test _cp_put_file: verify retry does not re-DELETE/re-PUT after PUT succeeded.
    shard_file = tmp_path / "x.logits.zst"
    shard_file.write_bytes(b"hello-shard")
    put_calls = {"delete": 0, "put": 0, "list": 0}

    def _f_del(url, **kw):
        put_calls["delete"] += 1
        return _Resp(204)

    def _f_put(url, data=None, **kw):
        put_calls["put"] += 1
        return _Resp(200)

    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(delete=_f_del, put=_f_put))

    def _f_list(_base, _pw):
        put_calls["list"] += 1
        if put_calls["list"] == 1:
            raise RuntimeError("transient list error")
        return {"x.logits.zst": len(b"hello-shard")}

    monkeypatch.setattr(mod, "_cp_list_files", _f_list)
    mod._cp_put_file(shard_file, "x.logits.zst", "pw", max_retries=3)
    assert put_calls == {"delete": 1, "put": 1, "list": 2}


# ---------------------------------------------------------------------------
# P2-063: WiSE-FT --keep-engram-from ft + --min-engram-retention 0.80
# ---------------------------------------------------------------------------


def test_p2_063_wise_ft_keep_engram_from_exempt_from_self_rejection(tmp_path):
    # Base has larger-norm Engram rows orthogonal to FT -> raw retention(sd_ft) == 0.0
    base_e = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    ft_e = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    p_base = tmp_path / "base.pt"
    p_ft = tmp_path / "ft.pt"
    torch.save(
        {"config": {"variant": "v4"}, "model_state_dict": {"engram_table.w": base_e, "w": torch.ones(2, 2)}},
        p_base,
    )
    torch.save(
        {"config": {"variant": "v4"}, "model_state_dict": {"engram_table.w": ft_e, "w": torch.ones(2, 2) * 3.0}},
        p_ft,
    )

    # Confirm raw probe scores 0.0 when comparing sd_ft against [sd_base, sd_ft]
    raw_probe = merge_wise_ft.engram_exclusive_retention(
        [{"engram_table.w": base_e}, {"engram_table.w": ft_e}],
        {"engram_table.w": ft_e},
    )
    assert raw_probe["retention"] == 0.0

    # With --keep-engram-from ft + --min-engram-retention 0.80, merge MUST succeed!
    out_ok = tmp_path / "merged_keep_ft.pt"
    res = merge_wise_ft.merge_checkpoints(
        [p_base, p_ft],
        out_ok,
        alpha=0.5,
        keep_engram_from="ft",
        min_engram_retention=0.80,
    )
    assert out_ok.is_file()
    assert torch.equal(res["model_state_dict"]["engram_table.w"], ft_e)
    assert res["merge_meta"]["engram_retention"]["gate_exempt"] is True
    assert res["merge_meta"]["engram_retention"]["gate_passed"] is True

    # Blind averaging without --keep-engram-from STILL rejects with non-circular guidance.
    with pytest.raises(merge_wise_ft.RetentionGateError, match="exempting them"):
        merge_wise_ft.merge_checkpoints(
            [p_base, p_ft],
            tmp_path / "merged_avg.pt",
            alpha=0.5,
            min_engram_retention=0.80,
        )


# ---------------------------------------------------------------------------
# P2-059 & P2-060: Decontamination fail-closed & all message roles
# ---------------------------------------------------------------------------


def test_p2_059_and_p2_060_decontam_fail_closed_and_all_roles(tmp_path, monkeypatch):
    # P2-059: Missing default eval cache dir must fail closed unless explicitly disabled
    monkeypatch.setattr(psr, "DEFAULT_EVAL_CACHE_DIR", str(tmp_path / "nonexistent_cache"))

    class _DummyTok:
        def encode(self, s, add_special_tokens=False):
            return [1, 2, 3]

    with pytest.raises(FileNotFoundError, match="Default eval cache dir"):
        psr.build_sft_reasoning_dataset(
            out_path=tmp_path / "out.jsonl",
            total_examples=2,
            eval_cache_dir=None,
            disable_contamination_filter=False,
            tokenizer=_DummyTok(),
            offline_synth_only=True,
        )

    # P2-060: _is_record_contaminated scans system, user, and assistant turns
    cf = psr.ContaminationFilter()
    eval_text = "Find the exact number of prime divisors of ninety thousand one hundred twenty three."
    cf.add_eval_text(eval_text)
    for role in ("user", "system", "assistant"):
        rec = {
            "messages": [
                {"role": role, "content": eval_text},
                {"role": "assistant" if role != "assistant" else "user", "content": "ok"},
            ]
        }
        assert psr._is_record_contaminated(rec, cf) is True, role

    # P2-060 in prepare_stage3_sft._finalize_chatml_record
    class _WordTok:
        def encode(self, s, add_special_tokens=False):
            return [1] * max(1, len(s.split()))

    for role in ("system", "user", "assistant"):
        msgs = [
            {"role": "system", "content": eval_text if role == "system" else "You are helpful."},
            {"role": "user", "content": eval_text if role == "user" else "Hello there."},
            {"role": "assistant", "content": eval_text if role == "assistant" else "Hi there!"},
        ]
        res = p3._finalize_chatml_record(
            msgs,
            source_tag="test",
            tokenizer=_WordTok(),
            max_assistant_tokens=256,
            max_total_tokens=1024,
            contamination_filter=cf,
            filter_slop=False,
            english_only=False,
            has_think=False,
        )
        assert res is None, f"Expected contaminated {role} turn to be rejected"


# ---------------------------------------------------------------------------
# P2-020: triton_ce quad-RBF opcheck (test_faketensor) on CPU and N==0
# ---------------------------------------------------------------------------


def test_p2_020_triton_ce_quad_rbf_opcheck_faketensor():
    torch.manual_seed(0)
    D, V = 16, 32
    w = torch.randn(V, D, dtype=torch.float32)
    c_det = torch.tensor(0.5, dtype=torch.float32)

    for N in (4, 0):
        h = torch.randn(N, D, dtype=torch.float32)
        q = torch.randn(N, D, dtype=torch.float32)
        t = torch.randint(0, V, (N,), dtype=torch.long) if N > 0 else torch.empty((0,), dtype=torch.long)

        # Single
        torch.library.opcheck(
            triton_ce._triton_quad_rbf_ce_fwd_op,
            (h, q, w, None, c_det, t, -100, 0.0, None),
            test_utils=("test_faketensor",),
        )
        # Dual
        torch.library.opcheck(
            triton_ce._triton_dual_quad_rbf_ce_fwd_op,
            (h, q, h.clone(), q.clone(), w, None, c_det, t, -100, 0.0, None),
            test_utils=("test_faketensor",),
        )
        # Multi
        hm = torch.randn(2, N, D, dtype=torch.float32)
        qm = torch.randn(2, N, D, dtype=torch.float32)
        torch.library.opcheck(
            triton_ce._triton_multi_quad_rbf_ce_fwd_op,
            (hm, qm, w, None, c_det, t, -100, 0.0, None, False),
            test_utils=("test_faketensor",),
        )


# ---------------------------------------------------------------------------
# P2-022: fused_ops _eot_dw_conv1d_bwd_op accumulates dx in fp32
# ---------------------------------------------------------------------------


def test_p2_022_eot_dw_conv1d_bwd_accumulates_dx_in_fp32():
    src = Path(fused_ops.__file__).read_text(encoding="utf-8")
    assert "dx_acc = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)" in src
    assert "dx_acc.to(DX_ptr.dtype.element_ty)" in src

    # Also verify bf16 ref accuracy on CPU matches fp32 accumulation cast once to bf16
    torch.manual_seed(0)
    B, T, D, K = 2, 32, 64, 4
    x = torch.randn(B, T, D, dtype=torch.bfloat16)
    dy = torch.randn(B, T, D, dtype=torch.bfloat16)
    w = torch.randn(D, K, dtype=torch.bfloat16)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, 15] = True
    bitmask = fused_ops.build_eot_tap_bitmask(mask, K)
    dx, dw, db = fused_ops._eot_dw_conv1d_bwd_op(dy, x, bitmask, w, K, True, True, True)
    dx_f32, _, _ = fused_ops._eot_dw_conv1d_bwd_op(
        dy.float(), x.float(), bitmask, w.float(), K, True, True, True
    )
    assert dx.dtype == torch.bfloat16
    assert torch.equal(dx, dx_f32.to(torch.bfloat16))


# ---------------------------------------------------------------------------
# P2-033: train.py --stop-before-decay --resume auto at start_step >= decay_start
# ---------------------------------------------------------------------------


def test_p2_033_train_stop_before_decay_resume_early_returns(tmp_path, monkeypatch):
    tiny_cfg = ModelConfig(
        vocab_size=128,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=32,
        is_looped=False,
        n_layers=2,
        use_engram=False,
        use_fused_ops=False,
        use_quad_rbf_head=False,
    )
    monkeypatch.setattr(train, "get_preset_config", lambda _v, **_kw: ModelConfig(**tiny_cfg.__dict__))

    out_dir = tmp_path / "run"
    base_argv = [
        "--variant", "plain_50m",
        "--synthetic",
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-fused-ops",
        "--no-compile",
        "--seq-len", "8",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-tokens", "64",  # total_steps = 4
        "--lr-schedule", "wsd",
        "--warmup-frac", "0.0",
        "--decay-frac", "0.5",  # decay_steps = 2, decay_start = 2
        "--stop-before-decay",
        "--eval-every", "0",
        "--save-every", "0",
        "--log-every", "10",
    ]
    res1 = train.train(train.parse_args(base_argv))
    assert res1["steps"] == 2
    assert (out_dir / "ckpt_stable_end.pt").is_file()
    assert not (out_dir / "ckpt_final.pt").exists()
    ckpt1 = torch.load(out_dir / "ckpt_stable_end.pt", map_location="cpu", weights_only=False)
    w1 = ckpt1["model_state_dict"]["tok_emb.weight"].clone()

    # Resuming with --stop-before-decay --resume auto must early-return without running decay steps.
    res2 = train.train(train.parse_args(base_argv + ["--resume", "auto"]))
    assert res2["steps"] == 2
    assert res2["tokens_seen"] == res1["tokens_seen"]
    assert res2["final_checkpoint"] == str(out_dir / "ckpt_stable_end.pt")
    assert not (out_dir / "ckpt_final.pt").exists()
    ckpt2 = torch.load(out_dir / "ckpt_stable_end.pt", map_location="cpu", weights_only=False)
    assert torch.equal(ckpt2["model_state_dict"]["tok_emb.weight"], w1)


# ---------------------------------------------------------------------------
# P2-055: Legacy OfflineLogitShardDataset exact epoch-boundary resume
# ---------------------------------------------------------------------------


def test_p2_055_legacy_logit_shard_dataset_exact_epoch_boundary_resume(tmp_path):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for i in range(2):
        toks = np.full((2, 9), i + 1, dtype=np.int32)
        tk_ids = np.zeros((2, 8, 2), dtype=np.int32)
        tk_lp = np.full((2, 8, 2), -0.5, dtype=np.float16)
        ls.write_logit_shard(
            shard_dir / f"shard_{i:03d}.logits.zst",
            teacher="t",
            vocab_size=64,
            stride=1,
            tokens=toks,
            topk_ids=tk_ids,
            topk_logprobs=tk_lp,
        )

    ds1 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=8, shuffle_shards=False, prefetch_batches=0
    )
    _ = ds1.next_batch()  # consumes shard 0 completely (2 seqs)
    _ = ds1.next_batch()  # consumes shard 1 completely -> order_idx == 2 == len(order), epoch == 0
    state = ds1.state_dict()
    assert state["order_idx"] == 2 and state["epoch"] == 0

    b_orig_next = ds1.next_batch()
    orig_epoch_after = ds1.state_dict()["epoch"]
    ds1.close()
    assert orig_epoch_after == 1

    ds2 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=8, shuffle_shards=False, prefetch_batches=0
    )
    ds2.load_state_dict(state)
    b_resumed_next = ds2.next_batch()
    resumed_epoch_after = ds2.state_dict()["epoch"]
    ds2.close()

    assert resumed_epoch_after == 1
    assert torch.equal(b_resumed_next[0], b_orig_next[0])


# ---------------------------------------------------------------------------
# P2-071 & P2-072: generate_rft_rollouts numeric 0 answer & overflow pass@k
# ---------------------------------------------------------------------------


def test_p2_071_and_p2_072_rft_numeric_zero_and_overflow_stats(tmp_path):
    # P2-071: numeric 0 answers are preserved (both plain JSONL and messages format)
    rp_plain = rft.normalize_prompt_record({"prompt": "What is 2 - 2?", "answer": 0, "task": "gsm8k"})
    assert rp_plain is not None and rp_plain.answer == "0"

    rp_msgs = rft.normalize_prompt_record(
        {
            "messages": [{"role": "user", "content": "What is 5 - 5?"}],
            "answer": 0,
            "task": "gsm8k",
        }
    )
    assert rp_msgs is not None and rp_msgs.answer == "0"

    # P2-072: overflow-dropped prompt must NOT deflate pass_at_1 / pass_at_n
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text(
        json.dumps({"prompt": "short", "answer": "4", "task": "gsm8k"}) + "\n"
        + json.dumps({"prompt": "a " * 30, "answer": "4", "task": "gsm8k"}) + "\n",
        encoding="utf-8",
    )

    class _SimpleTok:
        def encode(self, text, add_special_tokens=False):
            return [1] * max(1, len(text.split()))

        def decode(self, ids, skip_special_tokens=False):
            return " ".join("x" for _ in ids)

        def convert_tokens_to_ids(self, tok):
            return 2 if tok == "<|im_start|>" else (3 if tok == "<|im_end|>" else None)

    class _StubGen:
        def __init__(self):
            self.tokenizer = _SimpleTok()
            self.max_prompt_len = 16

        def generate(self, prompts):
            return [["#### 4"] for _ in prompts]

    args = rft.parse_args(
        [
            "--ckpt", str(tmp_path / "unused.pt"),
            "--out-dir", str(tmp_path / "out"),
            "--prompts", str(prompts_file),
            "--no-decontam",
            "--num-samples", "1",
            "--max-per-prompt", "1",
            "--replay-3a-frac", "0.0",
            "--min-cot-tokens", "0",
            "--allow-empty",
            "--seed", "42",
        ]
    )
    # Force the second prompt to hit the overflow_unrepresentable branch while prompt 1 stays valid
    orig_eff = rft._effective_conversations

    def _patched_eff(generator, conversations):
        write_convs, dropped, mid_trunc, _flags = orig_eff(generator, conversations)
        return write_convs, dropped, mid_trunc, [False, True]

    with mock.patch.object(rft, "_effective_conversations", side_effect=_patched_eff):
        manifest = rft.run_rft(args, generator=_StubGen(), contamination_filter=None)
    assert manifest["overflow_unrepresentable_dropped"] == 1
    assert manifest["prompts_seen"] == 1
    assert manifest["total_rollouts"] == 1
    assert manifest["correct_rollouts"] == 1
    assert manifest["pass_at_1"] == pytest.approx(1.0)
    assert manifest["pass_at_n"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# P2-075 & P2-079: eval_mc BOS preservation on left truncation & strict JSON
# ---------------------------------------------------------------------------


def test_p2_075_eval_mc_left_truncation_preserves_bos():
    class _FixedTok:
        bos_token_id = 999

        def encode(self, text, add_special_tokens=False):
            return [int(tok) for tok in text.split()]

    tok = _FixedTok()
    counters: dict[str, int] = {}
    out = eval_mc._tokenize_completion(
        tok,
        context="10 20 30 40 50",
        completion=" 60 70",
        max_seq_len=5,
        bos_mode="on",
        counters=counters,
    )
    assert out is not None
    inp_ids, tgt_slice, lo = out
    assert counters["truncated"] == 1
    # Full kept sequence must be [999, 40, 50, 60, 70] -> inp_ids = [999, 40, 50, 60]
    assert inp_ids[0] == 999
    assert inp_ids == [999, 40, 50, 60]
    assert tgt_slice == [60, 70]
    assert lo == 2


def test_p2_079_eval_mc_summary_json_sanitizes_nonfinite_and_skips_zero_byte_bpb(tmp_path, monkeypatch):
    # Verify _json_safe + allow_nan=False converts NaN/Inf to null cleanly
    raw = {"mean_acc": 0.5, "bpb": float("nan"), "nested": [float("inf"), -float("inf"), 1.0]}
    encoded = json.dumps(eval_mc._json_safe(raw), indent=2, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded == {"mean_acc": 0.5, "bpb": None, "nested": [None, None, 1.0]}

    # End-to-end eval_mc.main with --loop-ensemble 2,4 --bpb must emit valid RFC-8259 JSON (no NaN)
    m = _tiny_v4_model(vocab_size=128, eot_token_id=None)

    class _MockTok:
        bos_token_id = None
        eos_token_id = 1
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [10 + (ord(c) % 50) for c in text][:8] or [10]

    monkeypatch.setattr(eval_mc, "get_preset_config", lambda _v: m.cfg)
    monkeypatch.setattr(eval_mc, "load_qwen_tokenizer", lambda *_a, **_kw: _MockTok())
    monkeypatch.setattr(eval_mc, "build_canonicalization_table", lambda **_kw: (m.engram_table.canon_table, None))
    monkeypatch.setattr(eval_mc, "build_model", lambda *_a, **_kw: m)
    monkeypatch.setattr(
        eval_mc,
        "load_mc_task",
        lambda task, *a, **kw: [
            eval_mc.MCItem(
                context="Question: 1+1?",
                choices=[" 2", " 3"],
                label=0,
            )
        ],
    )
    out_json = tmp_path / "summary.json"
    summary = eval_mc.main(
        [
            "--tasks", "piqa",
            "--loop-ensemble", "2,4",
            "--bpb",
            "--device", "cpu",
            "--dtype", "fp32",
            "--out-json", str(out_json),
        ]
    )
    text = out_json.read_text(encoding="utf-8")
    assert "NaN" not in text
    parsed = json.loads(text)
    assert "bpb" not in parsed
    assert "bpb" not in summary


# ---------------------------------------------------------------------------
# P2-094 & P2-095: eval_reasoning think-loop-breaker when max_think_tokens==0
#                  and backwards search for earlier balanced \boxed{...}
# ---------------------------------------------------------------------------


def test_p2_094_think_loop_breaker_active_when_max_think_tokens_zero():
    # Minimal vocab: 1=<think>, 2=</think>, 3=\n, 4=A, 5=B, 6=eos
    vocab = {1: "<think>", 2: "</think>", 3: "\n", 4: "A", 5: "B", 6: "<|im_end|>"}

    class _Tok:
        eos_token_id = 6
        pad_token_id = 0

        def encode(self, s, add_special_tokens=False):
            if s == "</think>\n":
                return [2, 3]
            if s == "prompt":
                return [4]
            return [5]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(vocab.get(int(i), "?") for i in ids)

        def convert_tokens_to_ids(self, tok):
            return 6 if tok == "<|im_end|>" else None

    # Mock model emits <think> then repeats [4, 5, 4, 5, ...] forever; once </think>
    # is forced by the loop breaker, it emits EOS [6].
    class _LoopingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.step = 0
            self.saw_close = False

        def forward(self, input_ids, num_loops=None, return_logits=True, cache=None, **kw):
            B, T = input_ids.shape
            if (input_ids == 2).any().item():
                self.saw_close = True
            logits = torch.full((B, T, 8), -10.0)
            if self.saw_close:
                next_tok = 6
            elif self.step == 0:
                next_tok = 1  # <think>
            else:
                next_tok = 4 if (self.step % 2 == 1) else 5  # repeating 2-gram loop
            self.step += 1
            logits[:, -1, next_tok] = 10.0
            return SimpleNamespace(logits=logits)

    outs = eval_reasoning._generate_custom_exact_batch(
        _LoopingModel(),
        _Tok(),
        [[4]],
        max_new_tokens=60,
        max_think_tokens=0,  # unlimited think budget, breaker MUST still fire!
        max_seq_len=128,
        num_loops=None,
        device=torch.device("cpu"),
        autocast_ctx=nullcontext,
        think_loop_breaker=True,
        think_loop_window=8,
        think_loop_threshold=0.5,
        think_loop_streak=2,
    )
    assert len(outs) == 1
    assert "<think>" in outs[0]
    assert "</think>" in outs[0]
    # Stopped far earlier than max_new_tokens=60 because breaker forced </think>\n then EOS
    assert len(outs[0]) < 45


def test_p2_095_extract_last_boxed_falls_back_to_earlier_balanced_boxed():
    text = r"So the answer is \boxed{42}. Let me double check \boxed{4"
    assert eval_reasoning._extract_last_boxed(text) == "42"
    assert rt._raw_last_boxed(text) == "42"

    nested = r"Earlier \boxed{\frac{1}{2}} then truncated \boxed{\frac{1}{"
    assert eval_reasoning._extract_last_boxed(nested) == r"\frac{1}{2}"
    assert rt._raw_last_boxed(nested) == r"\frac{1}{2}"

    # All unclosed -> None / ""
    assert eval_reasoning._extract_last_boxed(r"Only \boxed{123") is None
    assert rt._raw_last_boxed(r"Only \boxed{123") == ""
