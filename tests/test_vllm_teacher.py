"""Unit tests for the local vLLM teacher backend (--teacher-vllm-url) in train_kd.py."""

from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import losses
import train_kd

REPO_ROOT = Path(__file__).resolve().parent.parent


class _WordTokenizer:
    """Lightweight deterministic word tokenizer for offline SFT KD tests."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = None
        self._special = {
            "<|endoftext|>": 0,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
        }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in text.split():
            if piece in self._special:
                ids.append(self._special[piece])
            else:
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                ids.append(10 + (h % (self.vocab_size - 10)))
        if not ids and "\n" in text:
            ids.append(6)
        return ids


class _CausalToyTeacher(nn.Module):
    """Strictly causal toy LM where logits[:, t] depend on input_ids[:, 0..t] (and NOT >t)."""

    def __init__(self, vocab_size: int = 128, d_model: int = 24) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, vocab_size, bias=True)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        e = self.emb(input_ids)  # (B, T, D)
        # Strictly causal prefix average so every position t depends on 0..t and never t+1.
        csum = torch.cumsum(e, dim=1)
        denom = torch.arange(1, e.shape[1] + 1, device=e.device, dtype=e.dtype).view(1, -1, 1)
        h = csum / denom
        return SimpleNamespace(logits=self.proj(h))


class _MockVLLMServer:
    """In-process ThreadingHTTPServer emulating vLLM's /v1/completions endpoint."""

    def __init__(
        self,
        handler_fn: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self._handler_fn = handler_fn
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != "/v1/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.requests.append(body)
                resp = parent._handler_fn(body)
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> "_MockVLLMServer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _make_teacher_vllm_handler(
    teacher: nn.Module,
    key_format: str = "token_id_dict",
    reverse_choices: bool = False,
    include_actual_prompt_token: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a mock /v1/completions handler backed by a real causal PyTorch teacher."""

    def _handle(body: dict[str, Any]) -> dict[str, Any]:
        prompts = body["prompt"]
        top_k = int(body["prompt_logprobs"])
        choices: list[dict[str, Any]] = []

        with torch.inference_mode():
            for b, seq in enumerate(prompts):
                inp = torch.tensor([seq], dtype=torch.long)
                logits = teacher(inp).logits[0]  # (L, V)
                logprobs = F.log_softmax(logits.float(), dim=-1)  # (L, V)
                L, V = logprobs.shape
                k_eff = min(top_k, V)

                # vLLM prompt_logprobs semantics:
                #   index 0 is None
                #   index i (1..L-1) is the distribution predicting seq[i] given seq[0..i-1],
                #   i.e., logprobs[i - 1, :]
                plp: list[Optional[dict[str, Any]]] = [None]
                for i in range(1, L):
                    vals, idxs = torch.topk(logprobs[i - 1], k=k_eff, dim=-1)
                    pos_dict: dict[str, Any] = {}
                    for rank, (tid_t, lp_t) in enumerate(zip(idxs.tolist(), vals.tolist()), start=1):
                        if key_format == "token_id_dict":
                            pos_dict[f"token_id:{tid_t}"] = {
                                "logprob": float(lp_t),
                                "rank": rank,
                                "decoded_token": f"token_id:{tid_t}",
                            }
                        elif key_format == "str_int_dict":
                            pos_dict[str(tid_t)] = {
                                "logprob": float(lp_t),
                                "rank": rank,
                                "decoded_token": f"token_id:{tid_t}",
                            }
                        elif key_format == "openai_top_logprobs":
                            pos_dict[f"token_id:{tid_t}"] = float(lp_t)
                        else:
                            raise ValueError(key_format)

                    # Emulate vLLM appending the actual prompt token if outside top-K (K+1 entries).
                    actual_tid = int(seq[i])
                    if include_actual_prompt_token and actual_tid not in idxs.tolist():
                        actual_lp = float(logprobs[i - 1, actual_tid].item())
                        if key_format == "token_id_dict":
                            pos_dict[f"token_id:{actual_tid}"] = {
                                "logprob": actual_lp,
                                "rank": k_eff + 1,
                                "decoded_token": f"token_id:{actual_tid}",
                            }
                        elif key_format == "str_int_dict":
                            pos_dict[str(actual_tid)] = {
                                "logprob": actual_lp,
                                "rank": k_eff + 1,
                                "decoded_token": f"token_id:{actual_tid}",
                            }
                        elif key_format == "openai_top_logprobs":
                            pos_dict[f"token_id:{actual_tid}"] = actual_lp

                    plp.append(pos_dict)

                if key_format == "openai_top_logprobs":
                    choices.append({"index": b, "text": "", "logprobs": {"top_logprobs": plp}})
                else:
                    choices.append({"index": b, "text": "", "prompt_logprobs": plp})

        if reverse_choices:
            choices = list(reversed(choices))
        return {"id": "cmpl-mock", "object": "text_completion", "choices": choices}

    return _handle


# ---------------------------------------------------------------------------
# 1. Exact zero off-by-one alignment & tail-token invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key_format", ["token_id_dict", "str_int_dict", "openai_top_logprobs"])
@pytest.mark.parametrize("reverse_choices", [False, True])
def test_vllm_teacher_zero_off_by_one_alignment(key_format: str, reverse_choices: bool):
    torch.manual_seed(7)
    V, B, T, K = 64, 3, 10, 8
    teacher = _CausalToyTeacher(vocab_size=V, d_model=16).eval()

    # Construct full sequences of length T+1 so x = seq[:, :-1], y = seq[:, 1:].
    seq = torch.randint(0, V, (B, T + 1), dtype=torch.long)
    x = seq[:, :-1]
    y = seq[:, 1:]

    # Ground-truth HF teacher top-K directly on x.
    ref_idx, ref_logits = train_kd.extract_teacher_topk(teacher, x, top_k=K)
    with torch.inference_mode():
        full_logp = F.log_softmax(teacher(x).logits.float(), dim=-1)
    ref_logp = full_logp.gather(-1, ref_idx)

    with _MockVLLMServer(
        _make_teacher_vllm_handler(
            teacher,
            key_format=key_format,
            reverse_choices=reverse_choices,
            include_actual_prompt_token=True,
        )
    ) as srv:
        client = train_kd.VLLMTeacherClient(
            url=srv.url, model="Qwen/Qwen4-35B-A3B-FP8", timeout=15.0, vocab_size=V
        )
        try:
            got_idx, got_logp = client.extract_topk(x, top_k=K, targets=y)
            # Also verify tail token choice (e.g. y=None or -100 at final token) does not alter
            # ANY position including t = T - 1.
            y_masked = y.clone()
            y_masked[:, -1] = -100
            got_idx_masked, got_logp_masked = client.extract_topk(x, top_k=K, targets=y_masked)
            got_idx_none, got_logp_none = client.extract_topk(x, top_k=K, targets=None)
        finally:
            client.close()

        assert len(srv.requests) == 3
        req0 = srv.requests[0]
        assert req0["model"] == "Qwen/Qwen4-35B-A3B-FP8"
        assert req0["max_tokens"] == 1
        assert req0["temperature"] == 0.0
        assert req0["prompt_logprobs"] == K
        assert req0["return_tokens_as_token_ids"] is True
        assert all(len(p) == T + 1 for p in req0["prompt"])
        for b in range(B):
            assert req0["prompt"][b][:T] == x[b].tolist()
            assert req0["prompt"][b][T] == int(y[b, -1].item())

    assert got_idx.shape == (B, T, K) and got_idx.dtype == torch.long
    assert got_logp.shape == (B, T, K) and got_logp.dtype == torch.float32
    assert torch.equal(got_idx, ref_idx), "Off-by-one or index mismatch vs HF extract_teacher_topk"
    assert torch.allclose(got_logp, ref_logp, atol=1e-5)
    assert torch.equal(got_idx, got_idx_masked)
    assert torch.allclose(got_logp, got_logp_masked, atol=1e-6)
    assert torch.equal(got_idx, got_idx_none)
    assert torch.allclose(got_logp, got_logp_none, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Mathematical equivalence: softmax(logprobs / T) == softmax(logits / T)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_logprobs_vs_logits_temperature_equivalence_and_kd_loss(temperature: float):
    torch.manual_seed(11)
    B, T, D, V, K = 2, 8, 16, 64, 10
    full_logits = torch.randn(B, T, V, dtype=torch.float32) * 3.0
    full_logprobs = F.log_softmax(full_logits, dim=-1)

    topk_logits, topk_idx = torch.topk(full_logits, k=K, dim=-1)
    topk_logprobs = full_logprobs.gather(-1, topk_idx)

    # Identity: softmax(log p / T) == softmax(z / T) because -log Z / T cancels.
    p_from_logits = F.softmax(topk_logits / temperature, dim=-1)
    p_from_logprobs = F.softmax(topk_logprobs / temperature, dim=-1)
    assert torch.allclose(p_from_logits, p_from_logprobs, atol=1e-6)

    # Identity carries identically through chunked_topk_kd_loss forward & backward.
    h1 = torch.randn(B, T, D, requires_grad=True)
    w1 = torch.randn(V, D, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    targets = torch.randint(0, V, (B, T))
    targets[0, :3] = -100

    tot1, kl1, ce1 = losses.chunked_topk_kd_loss(
        h1, w1, topk_idx, topk_logits, targets=targets, temperature=temperature, alpha=0.7, chunk_size=4
    )
    tot2, kl2, ce2 = losses.chunked_topk_kd_loss(
        h2, w2, topk_idx, topk_logprobs, targets=targets, temperature=temperature, alpha=0.7, chunk_size=4
    )
    tot1.backward()
    tot2.backward()

    assert torch.allclose(tot1, tot2, atol=1e-5)
    assert torch.allclose(kl1, kl2, atol=1e-5)
    assert torch.allclose(ce1, ce2, atol=1e-5)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Parsing token_id keys, integer keys, short top-K padding, vocab OOB guard
# ---------------------------------------------------------------------------


def test_parse_vllm_logprob_dict_key_formats_and_padding():
    # Mixed "token_id:123" string keys, plain digit keys, and raw int keys.
    entry = {
        "token_id:12": {"logprob": -0.2, "rank": 1, "decoded_token": "token_id:12"},
        "7": {"logprob": -1.5, "rank": 2},
        42: -0.8,
    }
    ids, vals = train_kd._parse_vllm_logprob_dict(entry, top_k=5, vocab_size=64)
    assert ids == [12, 42, 7, 0, 0]
    assert vals[:3] == pytest.approx([-0.2, -0.8, -1.5])
    assert vals[3:] == pytest.approx([-1e4, -1e4])

    # Padding slots contribute strictly zero probability mass under softmax(vals / T).
    probs = F.softmax(torch.tensor(vals, dtype=torch.float32) / 2.0, dim=-1)
    assert float(probs[3].item()) == 0.0
    assert float(probs[4].item()) == 0.0

    # Empty / None position pads cleanly to length top_k.
    ids_empty, vals_empty = train_kd._parse_vllm_logprob_dict(None, top_k=4, vocab_size=64)
    assert ids_empty == [0, 0, 0, 0]
    assert vals_empty == pytest.approx([-1e4] * 4)

    # Out-of-vocab token ID raises ValueError.
    with pytest.raises(ValueError, match="vocab_size"):
        train_kd._parse_vllm_logprob_dict({"token_id:999": -0.1}, top_k=2, vocab_size=64)

    # Non-ID decoded text key raises ValueError.
    with pytest.raises(ValueError, match="return_tokens_as_token_ids"):
        train_kd._parse_vllm_logprob_dict({"hello": -0.1}, top_k=2, vocab_size=64)


# ---------------------------------------------------------------------------
# 4. End-to-end 2-step CPU train_kd.py --teacher-vllm-url (shards + SFT -100)
# ---------------------------------------------------------------------------


def _tiny_student_overrides(vocab_size: int = 128) -> dict[str, Any]:
    return {
        "vocab_size": vocab_size,
        "dim": 24,
        "d_emb": 24,
        "d_ff": 48,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_prelude_layers": 1,
        "n_core_layers": 1,
        "n_coda_layers": 1,
        "default_num_loops": 2,
        "max_loops": 4,
        "max_seq_len": 64,
    }


def test_train_kd_vllm_end_to_end_pretrain_shards_and_sft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    V = 128
    torch.manual_seed(0)
    teacher = _CausalToyTeacher(vocab_size=V, d_model=24).eval()

    # Prove HF teacher loading is NEVER invoked when --teacher-vllm-url is set.
    def _forbid_hf_load(*args: Any, **kwargs: Any):
        raise AssertionError("load_teacher_model must not be called when --teacher-vllm-url is set")

    monkeypatch.setattr(train_kd, "load_teacher_model", _forbid_hf_load)

    # (a) Pretrain uint32 .bin shard run (2 steps)
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    rng = np.random.default_rng(123)
    tokens = rng.integers(0, V, size=4096, dtype=np.uint32)
    tokens.tofile(shard_dir / "train_000.bin")

    with _MockVLLMServer(_make_teacher_vllm_handler(teacher, key_format="token_id_dict")) as srv:
        out_pretrain = tmp_path / "kd_vllm_pretrain"
        args_pre = train_kd.parse_args(
            [
                "--variant",
                "looped_50m",
                "--teacher",
                "Qwen/Qwen4-35B-A3B-FP8",
                "--teacher-vllm-url",
                srv.url,
                "--teacher-vllm-model",
                "mock-qwen4-fp8",
                "--teacher-vllm-timeout",
                "30",
                "--data-path",
                str(shard_dir),
                "--out-dir",
                str(out_pretrain),
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-compile",
                "--no-fused-ops",
                "--ce-backend",
                "chunked",
                "--seq-len",
                "16",
                "--batch-size",
                "2",
                "--grad-accum",
                "1",
                "--max-steps",
                "2",
                "--top-k",
                "8",
                "--temperature",
                "2.0",
                "--alpha",
                "0.7",
                "--ce-chunk-size",
                "8",
                "--optimizer",
                "adamw",
                "--lr",
                "1e-3",
                "--log-every",
                "1",
                "--eval-every",
                "0",
                "--save-every",
                "0",
                "--val-batches",
                "1",
                "--prefetch-batches",
                "0",
                "--check-finite-grads",
            ]
        )
        res_pre = train_kd.train_kd(args_pre, student_overrides=_tiny_student_overrides(V))
        assert res_pre["steps"] == 2
        assert len(res_pre["loss_history"]) == 2
        assert all(torch.isfinite(torch.tensor(v)) for v in res_pre["loss_history"])
        assert len(srv.requests) == 2
        assert srv.requests[0]["model"] == "mock-qwen4-fp8"

        ckpt_pre = torch.load(res_pre["final_checkpoint"], map_location="cpu", weights_only=False)
        assert ckpt_pre["teacher_backend"] == "vllm"
        assert ckpt_pre["teacher_vllm_url"] == f"{srv.url}/v1/completions"
        assert ckpt_pre["sft_data"] is False

        # (b) SFT JSONL run with -100 assistant-only masking (2 steps)
        tok = _WordTokenizer(vocab_size=V)
        sft_jsonl = tmp_path / "sft.jsonl"
        rows = [
            {
                "messages": [
                    {"role": "user", "content": "What is 6 times 7?"},
                    {"role": "assistant", "content": "<think> 6 times 7 is 42 </think> #### 42"},
                ],
                "source": "gsm8k",
                "has_think": True,
            },
            {
                "messages": [
                    {"role": "user", "content": "Say hello briefly."},
                    {"role": "assistant", "content": "Hello! Happy to help you today."},
                ],
                "source": "smoltalk",
                "has_think": False,
            },
        ]
        with sft_jsonl.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        out_sft = tmp_path / "kd_vllm_sft"
        args_sft = train_kd.parse_args(
            [
                "--variant",
                "looped_50m",
                "--teacher",
                "Qwen/Qwen4-35B-A3B-FP8",
                "--teacher-vllm-url",
                srv.url,
                "--sft-data",
                str(sft_jsonl),
                "--out-dir",
                str(out_sft),
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-compile",
                "--no-fused-ops",
                "--ce-backend",
                "chunked",
                "--seq-len",
                "24",
                "--batch-size",
                "2",
                "--grad-accum",
                "1",
                "--max-steps",
                "2",
                "--top-k",
                "8",
                "--temperature",
                "2.0",
                "--alpha",
                "0.7",
                "--ce-chunk-size",
                "8",
                "--optimizer",
                "adamw",
                "--lr",
                "1e-3",
                "--log-every",
                "1",
                "--eval-every",
                "0",
                "--save-every",
                "0",
                "--prefetch-batches",
                "0",
                "--check-finite-grads",
            ]
        )
        res_sft = train_kd.train_kd(
            args_sft, student_overrides=_tiny_student_overrides(V), tokenizer=tok
        )
        assert res_sft["steps"] == 2
        assert len(res_sft["loss_history"]) == 2
        assert all(torch.isfinite(torch.tensor(v)) for v in res_sft["loss_history"])
        assert len(srv.requests) == 4
        # Default --teacher-vllm-model falls back to --teacher.
        assert srv.requests[2]["model"] == "Qwen/Qwen4-35B-A3B-FP8"

        ckpt_sft = torch.load(res_sft["final_checkpoint"], map_location="cpu", weights_only=False)
        assert ckpt_sft["teacher_backend"] == "vllm"
        assert ckpt_sft["sft_data"] is True
        assert ckpt_sft["sft_assistant_only"] is True


# ---------------------------------------------------------------------------
# 5. Shell script flags & syntax (run_g4.sh + launch_vllm_teacher.sh)
# ---------------------------------------------------------------------------


def test_vllm_shell_scripts_syntax_and_flags():
    for name in ("run_g4.sh", "launch_vllm_teacher.sh"):
        script = REPO_ROOT / name
        assert script.is_file(), f"missing {name}"
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n {name} failed: {res.stderr}"
        help_res = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
        assert help_res.returncode == 0, f"{name} --help failed: {help_res.stderr}"

    run_g4_text = (REPO_ROOT / "run_g4.sh").read_text(encoding="utf-8")
    assert "--teacher-vllm-url)" in run_g4_text
    assert "--teacher-vllm-model)" in run_g4_text
    assert "--teacher-vllm-timeout)" in run_g4_text
    assert "TEACHER_VLLM_ARGS" in run_g4_text

    launch_text = (REPO_ROOT / "launch_vllm_teacher.sh").read_text(encoding="utf-8")
    assert "Qwen/Qwen4-35B-A3B-FP8" in launch_text
    assert "--max-logprobs" in launch_text
    assert "--gpu-memory-utilization" in launch_text
    assert "--enable-prefix-caching" in launch_text
    assert "--port" in launch_text
