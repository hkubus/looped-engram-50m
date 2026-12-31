"""Regression tests for Kairo-100M v4 TPU pre-flight P0/P1/P2 fixes (HEAD 3278124+)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_kaggle_plan_emits_pallas_safe_flags() -> None:
    from jax_pretrain import plan as plan_mod
    from jax_pretrain import train_tpu

    plan = plan_mod.load_plan()
    cli = plan_mod.extra_args_to_cli(plan)
    assert "--ce-backend" in cli and cli[cli.index("--ce-backend") + 1] == "concat_k"
    assert "--no-use-splash-attn" in cli
    assert "--no-shard-engram" in cli
    assert "--engram-lazy-lion" in cli
    assert "--export-pt" in cli
    parsed = train_tpu.build_parser().parse_args(cli)
    assert parsed.ce_backend == "concat_k"
    assert parsed.use_splash_attn is False
    assert parsed.shard_engram is False


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: RuntimeError(
            "Pallas TPU requires a libtpu version that's at most a month old. "
            "Found version string:"
        ),
        lambda: NotImplementedError(
            "Mosaic kernels cannot be automatically partitioned. "
            "Please wrap the call in a shard_map."
        ),
    ],
)
def test_pallas_capability_fallback_on_runtime_and_not_implemented(
    monkeypatch: pytest.MonkeyPatch, exc_factory
) -> None:
    import jax
    from jax_pretrain import losses
    from jax_pretrain import model as jm

    jm.reset_pallas_tpu_capability_cache()
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")

    def _boom() -> None:
        raise exc_factory()

    monkeypatch.setattr(jm, "_probe_pallas_tpu_lowering", _boom)
    try:
        assert jm.pallas_tpu_supported() is False
        # cached fallback: auto CE must not try Pallas and must fall back cleanly
        assert losses._should_use_pallas_ce("auto", 248320) is False
        rng = np.random.default_rng(7)
        B, T, D, V = 2, 4, 8, 32
        h = jm.jnp.asarray(rng.normal(size=(B, T, D)).astype(np.float32))
        q = jm.jnp.asarray(rng.normal(size=(B, T, D)).astype(np.float32))
        w = jm.jnp.asarray(rng.normal(size=(V, D)).astype(np.float32))
        c = jm.jnp.asarray(0.3, dtype=np.float32)
        t = jm.jnp.asarray(rng.integers(0, V, size=(B, T), dtype=np.int32))
        loss = losses.chunked_quad_rbf_cross_entropy_jax(
            h, q, w, c, t, compute_dtype=jm.jnp.float32, ce_backend="auto"
        )
        assert np.isfinite(float(loss))
    finally:
        jm.reset_pallas_tpu_capability_cache()


def test_pallas_splash_runtime_error_falls_back_to_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jax
    import jax.numpy as jnp
    from jax_pretrain import model as jm
    from jax.experimental.pallas.ops.tpu import splash_attention

    jm.reset_pallas_tpu_capability_cache()
    rng = np.random.default_rng(3)
    q = jnp.asarray(rng.normal(size=(1, 8, 2, 4)).astype(np.float32))
    k = jnp.asarray(rng.normal(size=(1, 8, 1, 4)).astype(np.float32))
    v = jnp.asarray(rng.normal(size=(1, 8, 1, 4)).astype(np.float32))
    ref = jax.nn.dot_product_attention(q, k, v, is_causal=True)

    def _boom(*_a, **_k):
        raise RuntimeError("Pallas TPU requires a libtpu version that's at most a month old")

    monkeypatch.setattr(splash_attention, "make_splash_mha_single_device", _boom)
    try:
        out = jm._splash_causal_gqa_attention(q, k, v, interpret=True)
        np.testing.assert_allclose(np.asarray(out), np.asarray(ref), rtol=1e-6, atol=1e-6)
    finally:
        jm.reset_pallas_tpu_capability_cache()


def test_8_device_cpu_train_tpu_concat_k_no_splash_no_shard_engram(tmp_path: Path) -> None:
    """8 simulated CPU devices: forward+loss compile+step with plan recipe."""
    override = (
        "dim=32,n_heads=2,n_kv_heads=1,d_ff=64,d_emb=8,n_prelude_layers=1,"
        "n_core_layers=1,n_coda_layers=1,default_num_loops=1,max_loops=2,"
        "vocab_size=64,max_seq_len=16,eot_token_id=63,nope_layer_indices=(),"
        "engram_core_layer_idx=0,engram_2gram_primes=(17,19,23,29),"
        "engram_3gram_primes=(31,37,41,43),engram_dropout=0.0"
    )
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from jax_pretrain import train_tpu
rc = train_tpu.main([
    "--synthetic", "--config-variant", "looped_engram_100m_v4",
    "--override-config", {override!r},
    "--seq-len", "16", "--batch-size", "8", "--grad-accum", "1",
    "--max-steps", "1", "--out-dir", {str(tmp_path)!r},
    "--log-every", "1", "--eval-every", "0", "--ckpt-every", "0",
    "--max-wall-mins", "0", "--no-export-pt", "--dtype", "fp32",
    "--ce-backend", "concat_k", "--no-use-splash-attn", "--no-shard-engram",
])
sys.exit(rc)
"""
    env = dict(os.environ)
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + "\n" + proc.stderr[-2000:]
    assert "devices=8" in proc.stdout
    assert "[phase] xla compile + step 1" in proc.stdout
    assert (tmp_path / "metrics.jsonl").is_file()


def test_checkpoint_member_sha256_roundtrip_and_corruption_detected(tmp_path: Path) -> None:
    from jax_pretrain import checkpoint as ckpt

    params = {"w": np.arange(12, dtype=np.float32).reshape(3, 4)}

    class Cfg:
        def to_dict(self):
            return {"dim": 4}

    tar = tmp_path / "ckpt_latest_jax.tar"
    ckpt.save_jax_checkpoint(tar, params, None, Cfg(), step=3, tokens_seen=10, export_pt=False)
    state = ckpt.load_jax_checkpoint(tar, load_opt_state=False, numpy_only=True)
    hashes = state["meta"].get("member_sha256")
    assert isinstance(hashes, dict) and "params.safetensors" in hashes
    assert isinstance(state["params"]["w"], np.ndarray)

    # Flip one byte in the params member inside the tar.
    src = tmp_path / "src"
    src.mkdir()
    with tarfile.open(tar) as tf:
        for m in tf.getmembers():
            f = tf.extractfile(m)
            data = f.read() if f is not None else b""
            (src / m.name).write_bytes(data)
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    pfile = src / meta["files"]["params"]
    b = bytearray(pfile.read_bytes())
    b[-1] ^= 0xFF
    pfile.write_bytes(bytes(b))
    bad = tmp_path / "ckpt_bad.tar"
    with tarfile.open(bad, "w") as tf:
        for f in sorted(src.iterdir()):
            tf.add(f, arcname=f.name)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ckpt._verify_tar_checkpoint(bad)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ckpt.load_jax_checkpoint(bad, load_opt_state=False, numpy_only=True)


def test_cleanup_prunes_stale_tmp_and_quarantine_even_when_no_rotation(tmp_path: Path) -> None:
    from jax_pretrain import checkpoint as ckpt

    (tmp_path / "ckpt_step_1.tar").write_bytes(b"real")
    old_tmp = tmp_path / "ckpt_step_9.tar.999999.deadbeef.tmp"
    old_tmp.write_bytes(b"partial")
    old_q = tmp_path / "ckpt_step_8.tar.quarantine"
    old_q.write_bytes(b"bad")
    cur_tmp = tmp_path / f"ckpt_step_9.tar.{os.getpid()}.deadbeef.tmp"
    cur_tmp.write_bytes(b"in-flight")
    deleted = ckpt.cleanup_old_checkpoints(tmp_path, keep_last=1)
    assert old_tmp in deleted and old_q in deleted
    assert not old_tmp.exists() and not old_q.exists()
    assert cur_tmp.exists()


def test_sticky_nan_exceeded_latch_survives_recovery() -> None:
    import jax.numpy as jnp
    from jax_pretrain.train_tpu import _update_nan_counters_device

    consec = jnp.int32(0)
    skipped = jnp.int32(0)
    exceeded = jnp.bool_(False)
    consec, skipped, exceeded = _update_nan_counters_device(
        consec, skipped, jnp.bool_(False), exceeded, 2
    )
    assert int(consec) == 1 and bool(exceeded) is False
    consec, skipped, exceeded = _update_nan_counters_device(
        consec, skipped, jnp.bool_(False), exceeded, 2
    )
    consec, skipped, exceeded = _update_nan_counters_device(
        consec, skipped, jnp.bool_(False), exceeded, 2
    )
    assert int(consec) == 3 and bool(exceeded) is True
    # recovery resets consecutive count but must NOT clear the sticky latch
    consec, skipped, exceeded = _update_nan_counters_device(
        consec, skipped, jnp.bool_(True), exceeded, 2
    )
    assert int(consec) == 0 and bool(exceeded) is True and int(skipped) == 3
