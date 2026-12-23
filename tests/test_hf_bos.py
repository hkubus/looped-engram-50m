"""Unit tests for HF <bos> token handling in eval_mc.py and eval_reasoning.py."""

from __future__ import annotations

from types import SimpleNamespace

import torch

import eval_mc
import eval_reasoning


class _DummyTokenizer:
    """Minimal tokenizer stub with configurable BOS behavior and chat_template."""

    def __init__(
        self,
        *,
        add_bos_token: bool = False,
        bos_token: str | None = "<bos>",
        bos_token_id: int | None = 2,
        chat_template: str | None = None,
        merge_boundary: bool = False,
    ) -> None:
        self.add_bos_token = add_bos_token
        self.bos_token = bos_token
        self.bos_token_id = bos_token_id
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.padding_side = "right"
        self.chat_template = chat_template
        self._merge_boundary = merge_boundary

    def _word_ids(self, text: str) -> list[int]:
        ids: list[int] = []
        idx = 0
        while idx < len(text):
            if self.bos_token and text.startswith(self.bos_token, idx) and self.bos_token_id is not None:
                ids.append(self.bos_token_id)
                idx += len(self.bos_token)
            else:
                ch = text[idx]
                ids.append(10 + (ord(ch) % 50))
                idx += 1
        return ids

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = self._word_ids(text)
        if self._merge_boundary and len(ids) >= 2 and text.endswith("B"):
            # Simulate a BPE merge across context/completion boundary.
            ids = ids[:-2] + [99]
        if add_special_tokens and self.add_bos_token and self.bos_token_id is not None:
            ids = [self.bos_token_id] + ids
        return ids

    def apply_chat_template(
        self, messages, tokenize: bool = False, add_generation_prompt: bool = True
    ) -> str:
        assert not tokenize
        content = messages[0]["content"]
        prefix = f"{self.bos_token}<start_of_turn>user\n" if self.bos_token else "<start_of_turn>user\n"
        suffix = "<end_of_turn>\n<start_of_turn>model\n" if add_generation_prompt else "<end_of_turn>\n"
        return f"{prefix}{content}{suffix}"

    def __call__(
        self,
        texts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = False,
        add_special_tokens: bool = True,
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        rows = [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
        max_len = max(len(r) for r in rows)
        input_ids = []
        attn_mask = []
        for r in rows:
            pad = max_len - len(r)
            if self.padding_side == "left":
                input_ids.append([self.pad_token_id] * pad + r)
                attn_mask.append([0] * pad + [1] * len(r))
            else:
                input_ids.append(r + [self.pad_token_id] * pad)
                attn_mask.append([1] * len(r) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        }

    def batch_decode(self, token_ids, skip_special_tokens: bool = False) -> list[str]:
        return ["ok" for _ in token_ids]


class _CaptureGenerateModel:
    def __init__(self) -> None:
        self.last_input_ids: torch.Tensor | None = None

    def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, pad_token_id):
        self.last_input_ids = input_ids.clone()
        extra = torch.full((input_ids.shape[0], 1), 42, dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, extra], dim=1)


def test_eval_mc_prepends_single_bos_when_enabled():
    tok = _DummyTokenizer(add_bos_token=True, bos_token="<bos>", bos_token_id=2)
    ctx_raw = tok.encode("abc", add_special_tokens=False)
    comp_raw = tok.encode("de", add_special_tokens=False)

    inp_ids, tgt_slice, lo = eval_mc._tokenize_completion(tok, "abc", "de", max_seq_len=32)

    assert inp_ids[0] == 2
    assert inp_ids.count(2) == 1
    assert inp_ids == [2] + ctx_raw + comp_raw[:-1]
    assert tgt_slice == comp_raw
    assert lo == len(ctx_raw)  # [2, a, b, c] -> index 3 predicts 'd'
    assert len(inp_ids) - lo == len(tgt_slice)


def test_eval_mc_no_double_bos_with_precomputed_ctx_ids():
    tok = _DummyTokenizer(add_bos_token=True, bos_token="<bos>", bos_token_id=2)
    ctx_with_bos = [2] + tok.encode("abc", add_special_tokens=False)
    ctx_without_bos = tok.encode("abc", add_special_tokens=False)

    res_with = eval_mc._tokenize_completion(tok, "abc", "de", 32, ctx_ids=ctx_with_bos)
    res_without = eval_mc._tokenize_completion(tok, "abc", "de", 32, ctx_ids=ctx_without_bos)

    assert res_with == res_without
    assert res_with is not None
    assert res_with[0].count(2) == 1
    # Caller's list must not be mutated.
    assert ctx_without_bos[0] != 2


def test_eval_mc_bos_boundary_merge_and_overflow_alignment():
    tok = _DummyTokenizer(
        add_bos_token=True, bos_token="<bos>", bos_token_id=2, merge_boundary=True
    )
    # Force fallback via boundary merge:
    inp_ids, tgt_slice, lo = eval_mc._tokenize_completion(tok, "a", "B", max_seq_len=32)
    assert inp_ids == [2] + tok.encode("a", add_special_tokens=False)
    assert tgt_slice == tok.encode("B", add_special_tokens=False)
    assert lo == 1
    assert len(inp_ids) - lo == len(tgt_slice)

    # Overflow truncation keeps tgt_slice and lo consistent:
    tok_plain = _DummyTokenizer(add_bos_token=True, bos_token="<bos>", bos_token_id=2)
    inp_t, tgt_t, lo_t = eval_mc._tokenize_completion(tok_plain, "abcdef", "gh", max_seq_len=4)
    assert len(inp_t) == 3  # max_seq_len - 1
    assert len(inp_t) - lo_t == len(tgt_t)
    assert tgt_t == tok_plain.encode("gh", add_special_tokens=False)


def test_eval_mc_no_bos_when_disabled():
    tok_qwen = _DummyTokenizer(add_bos_token=False, bos_token=None, bos_token_id=None)
    ctx_raw = tok_qwen.encode("abc", add_special_tokens=False)
    comp_raw = tok_qwen.encode("de", add_special_tokens=False)

    inp_ids, tgt_slice, lo = eval_mc._tokenize_completion(tok_qwen, "abc", "de", max_seq_len=32)
    assert inp_ids == ctx_raw + comp_raw[:-1]
    assert tgt_slice == comp_raw
    assert lo == len(ctx_raw) - 1
    assert 2 not in inp_ids

    tok_no_flag = SimpleNamespace(
        bos_token_id=2,
        encode=lambda text, add_special_tokens=False: tok_qwen.encode(text, add_special_tokens=False),
    )
    assert eval_mc._should_prepend_bos(tok_no_flag) is None


def test_eval_mc_prepends_single_bos_when_post_processor_adds_bos():
    """transformers 5.x GemmaTokenizer has add_bos_token=False but prepends BOS via post_processor."""

    class _PostProcTokenizer(_DummyTokenizer):
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            ids = self._word_ids(text)
            if add_special_tokens:
                ids = [2] + ids
            return ids

    tok = _PostProcTokenizer(add_bos_token=False, bos_token="<bos>", bos_token_id=2)
    assert eval_mc._should_prepend_bos(tok) == 2
    inp_ids, tgt_slice, lo = eval_mc._tokenize_completion(tok, "abc", "de", max_seq_len=32)
    assert inp_ids[0] == 2
    assert inp_ids.count(2) == 1
    assert len(inp_ids) - lo == len(tgt_slice)


def test_eval_reasoning_generate_hf_single_bos_with_chat_template():
    tok = _DummyTokenizer(
        add_bos_token=True,
        bos_token="<bos>",
        bos_token_id=2,
        chat_template="gemma",
    )
    model = _CaptureGenerateModel()

    out = eval_reasoning.generate_hf(
        model=model,
        tokenizer=tok,
        prompts=["What is 2+2?"],
        max_new_tokens=4,
        batch_size=2,
        device=torch.device("cpu"),
    )

    assert out == ["ok"]
    assert model.last_input_ids is not None
    row = model.last_input_ids[0].tolist()
    assert row[0] == 2
    assert row[1] != 2
    assert row.count(2) == 1


def test_eval_reasoning_enable_thinking_and_unclosed_think():
    class _ThinkingTokenizer(_DummyTokenizer):
        def apply_chat_template(
            self,
            messages,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool | None = None,
        ) -> str:
            assert not tokenize
            content = messages[0]["content"]
            if enable_thinking is True:
                return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        def batch_decode(self, token_ids, skip_special_tokens: bool = False) -> list[str]:
            return ["so maybe 42 is" for _ in token_ids]

    tok = _ThinkingTokenizer(
        add_bos_token=False, bos_token=None, bos_token_id=None, chat_template="qwen35"
    )
    model = _CaptureGenerateModel()

    out_think = eval_reasoning.generate_hf(
        model=model,
        tokenizer=tok,
        prompts=["2+2?"],
        max_new_tokens=4,
        batch_size=1,
        device=torch.device("cpu"),
        enable_thinking=True,
    )
    assert out_think == ["<think>\nso maybe 42 is"]
    assert eval_reasoning.extract_numeric_answer(out_think[0]) is None

    out_nothink = eval_reasoning.generate_hf(
        model=model,
        tokenizer=tok,
        prompts=["2+2?"],
        max_new_tokens=4,
        batch_size=1,
        device=torch.device("cpu"),
        enable_thinking=False,
    )
    assert out_nothink == ["so maybe 42 is"]
    assert eval_reasoning.extract_numeric_answer(out_nothink[0]) == "42"
