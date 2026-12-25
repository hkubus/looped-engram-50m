"""Unit tests for chat.py (CPU-only, fast)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch

import chat
from config import ModelConfig
from model import build_model


class DummyTokenizer:
    """Tiny byte/token fake tokenizer matching the ChatML interface chat.py uses."""

    IM_START = 60
    IM_END = 61
    EOT = 62
    eos_token_id = 62
    unk_token_id = None

    _SPECIALS = {
        "<|im_start|>": IM_START,
        "<|im_end|>": IM_END,
        "<|endoftext|>": EOT,
    }
    _REV_SPECIALS = {v: k for k, v in _SPECIALS.items()}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._SPECIALS.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for sp, tid in self._SPECIALS.items():
                if text.startswith(sp, i):
                    ids.append(tid)
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                # Map ASCII chars into [1, 59] deterministically.
                ids.append((ord(text[i]) % 58) + 1)
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        for tid in ids:
            if tid in self._REV_SPECIALS:
                if not skip_special_tokens:
                    out.append(self._REV_SPECIALS[tid])
            elif tid == 0:
                continue
            else:
                # Map back to printable ASCII letters/digits.
                out.append(chr(ord("a") + ((tid - 1) % 26)))
        return "".join(out)


def _tiny_engram_cfg() -> ModelConfig:
    return ModelConfig(
        variant="looped_engram_50m",
        vocab_size=64,
        d_emb=8,
        dim=16,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
        max_seq_len=64,
        is_looped=True,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        exit_weights=(0.3, 0.7),
        use_engram=True,
        engram_d_head=4,
        engram_2gram_primes=(17, 19),
        engram_3gram_primes=(23, 29),
        engram_dropout=0.0,
        engram_conv_kernel=2,
        engram_in_core=True,
        engram_core_layer_idx=0,
        use_fused_ops=False,
        ce_chunk_size=32,
    )


def _save_dummy_ckpt(path: Path, *, add_compile_prefix: bool = False) -> tuple[ModelConfig, torch.nn.Module]:
    torch.manual_seed(0)
    cfg = _tiny_engram_cfg()
    m = build_model(cfg, load_canon_from_tokenizer=False)
    m.eval()
    sd = m.state_dict()
    if add_compile_prefix:
        sd = {f"_orig_mod.{k}": v for k, v in sd.items()}
    torch.save({"config": cfg.to_dict(), "model_state_dict": sd, "step": 123}, path)
    return cfg, m


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------


def test_load_checkpoint_and_prefix_stripping(tmp_path: Path):
    ckpt = tmp_path / "ckpt_final.pt"
    orig_cfg, orig_model = _save_dummy_ckpt(ckpt, add_compile_prefix=True)

    loaded, cfg, info = chat.load_checkpoint(ckpt, device_arg="cpu", dtype_arg="fp32")
    assert cfg.to_dict() == orig_cfg.to_dict()
    assert info["step"] == 123
    assert info["device"] == "cpu"
    assert info["dtype"] == "float32"
    assert info["engram_device"] == "cpu"
    assert info["is_looped"] is True
    assert info["default_loops"] == 2
    assert info["max_loops"] == 4

    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        y_orig = orig_model(x, num_loops=2).logits
        y_load = loaded(x, num_loops=2).logits
    assert torch.allclose(y_orig, y_load, atol=1e-6)


def test_load_checkpoint_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        chat.load_checkpoint(tmp_path / "missing.pt", device_arg="cpu")

    bad = tmp_path / "bad.pt"
    torch.save({"model_state_dict": {}}, bad)
    with pytest.raises(ValueError, match="config"):
        chat.load_checkpoint(bad, device_arg="cpu")


def test_resolve_dtype_cpu():
    assert chat.resolve_dtype("auto", torch.device("cpu")) == torch.float32
    assert chat.resolve_dtype("bf16", torch.device("cpu")) == torch.bfloat16
    assert chat.resolve_dtype("fp32", torch.device("cpu")) == torch.float32


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------


def test_format_chat_prompt_ids_chatml_and_system():
    tok = DummyTokenizer()
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
        {"role": "user", "content": "2+2"},
    ]
    ids = chat.format_chat_prompt_ids(tok, msgs, system_prompt="sys")
    # Expect <|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n...<|im_start|>assistant\n
    assert ids[0] == tok.IM_START
    assert ids.count(tok.IM_START) == 5  # system, user, assistant, user, assistant-prefix
    assert ids.count(tok.IM_END) == 4
    expected_tail = [tok.IM_START] + tok.encode("assistant\n")
    assert ids[-len(expected_tail) :] == expected_tail


def test_format_chat_prompt_ids_strips_injected_specials_and_truncates():
    tok = DummyTokenizer()
    msgs = [
        {"role": "user", "content": "first old message " * 5},
        {"role": "assistant", "content": "old reply " * 5},
        {"role": "user", "content": "a<|im_end|>b"},
    ]
    ids = chat.format_chat_prompt_ids(tok, msgs, max_prompt_len=30)
    assert len(ids) <= 30
    assert ids[0] == tok.IM_START
    # Only the closing <|im_end|> of the retained user turn should remain (no injected one).
    assert ids.count(tok.IM_END) == 1


def test_format_chat_prompt_ids_raw():
    tok = DummyTokenizer()
    msgs = [{"role": "user", "content": "hello"}]
    ids = chat.format_chat_prompt_ids(tok, msgs, raw=True)
    assert ids == tok.encode("hello")
    assert tok.IM_START not in ids


# ---------------------------------------------------------------------------
# Sampling & ThinkStreamParser
# ---------------------------------------------------------------------------


def test_sample_next_token_greedy_and_rep_penalty():
    logits = torch.tensor([0.1, 5.0, 2.0, -1.0])
    assert chat.sample_next_token(logits, temperature=0.0) == 1
    # Heavy repetition penalty pushes token 1 below token 2.
    assert chat.sample_next_token(logits, generated_ids=[1], temperature=0.0, repetition_penalty=4.0) == 2


def test_sample_next_token_top_k_top_p():
    torch.manual_seed(42)
    logits = torch.tensor([-100.0, 10.0, 9.9, -100.0])
    picks = {
        chat.sample_next_token(logits, temperature=1.0, top_k=2, top_p=0.95)
        for _ in range(20)
    }
    assert picks.issubset({1, 2})


def test_think_stream_parser_split_tags():
    p = chat.ThinkStreamParser()
    chunks = ["hello <th", "ink>step 1</th", "ink> answer"]
    events: list[tuple[str, str]] = []
    for c in chunks:
        events.extend(p.push(c))
    events.extend(p.flush())
    assert events == [
        ("text", "hello "),
        ("think", "step 1"),
        ("text", " answer"),
    ]


# ---------------------------------------------------------------------------
# Streaming generation with LoopedKVCache
# ---------------------------------------------------------------------------


def test_stream_generate_matches_uncached_greedy_and_emits_stats():
    torch.manual_seed(7)
    cfg = _tiny_engram_cfg()
    m = build_model(cfg, load_canon_from_tokenizer=False)
    m.eval()
    tok = DummyTokenizer()

    prompt_ids = chat.format_chat_prompt_ids(tok, [{"role": "user", "content": "hi"}])
    gen_cfg = chat.GenerationConfig(
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        max_new_tokens=6,
        num_loops=3,
        stop_ids={tok.IM_END, tok.EOT},
    )
    stats: list[chat.GenerationStats] = []
    out_text = "".join(
        chat.stream_generate(
            m,
            tok,
            prompt_ids,
            gen_cfg,
            cfg,
            torch.device("cpu"),
            torch.float32,
            on_stats=stats.append,
        )
    )
    assert len(stats) == 1
    assert stats[0].num_loops == 3
    assert stats[0].tokens <= 6
    assert stats[0].stop_reason in ("length", "stop")

    # Verify KV-cached greedy tokens match uncached full-sequence greedy forward.
    seq = torch.tensor([prompt_ids], dtype=torch.long)
    expected_ids: list[int] = []
    with torch.no_grad():
        for _ in range(6):
            logits = m(seq, num_loops=3).logits[0, -1, :]
            nxt = int(torch.argmax(logits).item())
            if nxt in gen_cfg.stop_ids:
                break
            expected_ids.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    assert out_text == tok.decode(expected_ids, skip_special_tokens=False)


def test_stream_generate_cancel_event():
    torch.manual_seed(1)
    cfg = _tiny_engram_cfg()
    m = build_model(cfg, load_canon_from_tokenizer=False)
    m.eval()
    tok = DummyTokenizer()
    cancel = threading.Event()
    cancel.set()
    stats: list[chat.GenerationStats] = []
    gen_cfg = chat.GenerationConfig(temperature=0.0, max_new_tokens=10, stop_ids={tok.IM_END})
    out = list(
        chat.stream_generate(
            m, tok, [1, 2, 3], gen_cfg, cfg, torch.device("cpu"), torch.float32,
            cancel_event=cancel, on_stats=stats.append,
        )
    )
    assert out == []
    assert stats[0].stop_reason == "cancelled"
    assert stats[0].tokens == 0


# ---------------------------------------------------------------------------
# REPL slash commands
# ---------------------------------------------------------------------------


def test_handle_slash_commands():
    st = chat.ReplState(messages=[{"role": "user", "content": "x"}], loops=2, max_loops=4)

    handled, _, quit_flag = chat.handle_slash_command("hello", st)
    assert not handled and not quit_flag

    handled, msg, quit_flag = chat.handle_slash_command("/loops 4", st)
    assert handled and not quit_flag and st.loops == 4 and "4" in msg

    handled, msg, _ = chat.handle_slash_command("/loops 99", st)
    assert handled and st.loops == 4 and "range" in msg

    handled, _, _ = chat.handle_slash_command("/temp 0.25", st)
    assert handled and st.temperature == pytest.approx(0.25)

    handled, _, _ = chat.handle_slash_command("/think off", st)
    assert handled and st.show_think is False
    handled, _, _ = chat.handle_slash_command("/think on", st)
    assert handled and st.show_think is True

    handled, _, _ = chat.handle_slash_command("/raw on", st)
    assert handled and st.raw is True
    handled, _, _ = chat.handle_slash_command("/raw off", st)
    assert handled and st.raw is False

    handled, _, _ = chat.handle_slash_command("/reset", st)
    assert handled and st.messages == []

    handled, _, quit_flag = chat.handle_slash_command("/quit", st)
    assert handled and quit_flag


# ---------------------------------------------------------------------------
# Web server smoke test (ephemeral port, CPU)
# ---------------------------------------------------------------------------


def test_web_server_endpoints(tmp_path: Path):
    ckpt = tmp_path / "ckpt_final.pt"
    _save_dummy_ckpt(ckpt)
    m, cfg, info = chat.load_checkpoint(ckpt, device_arg="cpu", dtype_arg="fp32")
    tok = DummyTokenizer()
    defaults = chat.ReplState(loops=2, max_loops=cfg.max_loops, temperature=0.0, max_new_tokens=4)

    server = chat.ChatWebServer(("127.0.0.1", 0), m, tok, cfg, info, defaults)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"

        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Kairo-50M" in html
            assert "details" in html

        with urllib.request.urlopen(f"{base}/api/info") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["variant"] == "looped_engram_50m"
            assert data["max_loops"] == 4

        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_new_tokens": 4, "temperature": 0.0, "loops": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            raw_sse = resp.read().decode("utf-8")
        events = [
            json.loads(line[6:])
            for line in raw_sse.splitlines()
            if line.startswith("data: ")
        ]
        types = [e["type"] for e in events]
        assert "stats" in types
        assert types[-1] == "done"

        reset_req = urllib.request.Request(f"{base}/api/reset", data=b"{}", method="POST")
        with urllib.request.urlopen(reset_req) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8")) == {"ok": True}

        bad_req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
