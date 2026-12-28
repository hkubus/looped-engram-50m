"""Offline unit tests for eval_mc.py sciq / lambada / arc_challenge task support.

Covers JSONL bundle loading, HF-loader prompt formatting (mocked `datasets`),
exact generative scoring semantics (lm-eval-harness `is_greedy` / word-level ppl),
CLI task parsing (presets + aliases), LoopCD kwarg pass-through, and the
MC-only MEAN aggregation. All tests run on CPU with tiny mock models/tokenizers.
"""

from __future__ import annotations

import json
import math
import string
import sys
import types
import warnings
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import eval_mc


# ---------------------------------------------------------------------------
# helpers: fake `datasets` module, char tokenizer, tiny deterministic LM
# ---------------------------------------------------------------------------


class _FakeDataset:
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)


def _install_fake_datasets(monkeypatch, handler):
    """handler(repo, args, kwargs) -> list[dict] rows (or raises)."""
    mod = types.ModuleType("datasets")

    def load_dataset(repo, *args, **kwargs):
        return _FakeDataset(handler(repo, args, kwargs))

    mod.load_dataset = load_dataset
    monkeypatch.setitem(sys.modules, "datasets", mod)
    return mod


class _CharTokenizer:
    """Deterministic offline char-level tokenizer (ids start at 1; 0 reserved)."""

    bos_token_id = None
    add_bos_token = False

    def __init__(self) -> None:
        chars = string.printable  # digits+letters+punctuation+whitespace (incl. \n)
        self.char2id = {ch: i + 1 for i, ch in enumerate(chars)}
        self.vocab_size = len(self.char2id) + 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.char2id[ch] for ch in text]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        id2char = {v: k for k, v in self.char2id.items()}
        return "".join(id2char.get(int(i), "") for i in ids)


class _ToyLM(torch.nn.Module):
    """Tiny causal LM over the char vocab; forward mimics the internal model API."""

    def __init__(self, vocab_size: int, d: int = 16, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Embedding(vocab_size, d)
        self.head = torch.nn.Linear(d, vocab_size)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.1)
            self.head.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.1)
            self.head.bias.copy_(torch.randn(vocab_size, generator=g) * 0.1)
        self.seen_loopcd: dict = {}

    def forward(
        self,
        inp,
        num_loops=None,
        return_logits=True,
        loopcd_mode=None,
        loopcd_early_loop=1,
        loopcd_alpha=0.0,
        loopcd_beta=0.0,
        **kw,
    ):
        if loopcd_mode is not None:
            self.seen_loopcd = {
                "loopcd_mode": loopcd_mode,
                "loopcd_early_loop": loopcd_early_loop,
                "loopcd_alpha": loopcd_alpha,
                "loopcd_beta": loopcd_beta,
            }
        h = self.emb(inp)
        logits = self.head(h)
        return SimpleNamespace(logits=logits)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI task parsing
# ---------------------------------------------------------------------------


def test_resolve_tasks_default_backward_compatible():
    args = eval_mc.parse_args([])
    assert args.tasks == "hellaswag,piqa,arc_easy,arc_challenge,winogrande"
    assert eval_mc.resolve_tasks(args.tasks) == [
        "hellaswag",
        "piqa",
        "arc_easy",
        "arc_challenge",
        "winogrande",
    ]


def test_resolve_tasks_presets_and_aliases():
    full7 = [
        "hellaswag",
        "piqa",
        "arc_easy",
        "arc_challenge",
        "winogrande",
        "sciq",
        "lambada",
    ]
    assert eval_mc.resolve_tasks("all") == full7
    assert eval_mc.resolve_tasks("full7") == full7
    assert eval_mc.resolve_tasks("sciq,lambada") == ["sciq", "lambada"]
    assert eval_mc.resolve_tasks("lambada_openai") == ["lambada"]
    assert eval_mc.resolve_tasks("sciq, sciq ,lambada_openai") == ["sciq", "lambada"]
    assert eval_mc.resolve_tasks("all,sciq") == full7  # preset + dedupe


def test_resolve_tasks_rejects_unknown_and_empty():
    with pytest.raises(ValueError, match="Unknown task"):
        eval_mc.resolve_tasks("sciq,not_a_task")
    with pytest.raises(ValueError, match="No tasks selected"):
        eval_mc.resolve_tasks(" , ")


def test_parse_args_tasks_flag_accepts_presets():
    assert eval_mc.parse_args(["--tasks", "all"]).tasks == "all"
    assert eval_mc.parse_args(["--tasks", "sciq,lambada_openai"]).tasks == "sciq,lambada_openai"


# ---------------------------------------------------------------------------
# sciq
# ---------------------------------------------------------------------------


def test_sciq_bundle_loading_prefers_test_split(tmp_path: Path):
    _write_jsonl(
        tmp_path / "sciq.jsonl",
        [
            {
                "context": "Support text.\nQuestion: Q1?\nAnswer:",
                "choices": [" a", " b", " c", " d"],
                "label": 3,
            },
            {
                "context": "\nQuestion: Q2?\nAnswer:",
                "choices": [" w", " x", " y", " z"],
                "label": 3,
            },
        ],
    )
    _write_jsonl(
        tmp_path / "sciq_test.jsonl",
        [{"context": "T\nQuestion: Q3?\nAnswer:", "choices": [" 1", " 2", " 3", " 4"], "label": 3}],
    )
    items = eval_mc.load_mc_task_from_bundle("sciq", tmp_path)
    # sciq_test.jsonl (test split) preferred: lm-eval-harness evaluates sciq on
    # test_split when defined (ConfigurableTask.eval_docs prefers test_docs).
    assert len(items) == 1
    assert items[0].context == "T\nQuestion: Q3?\nAnswer:"
    assert items[0].choices == [" 1", " 2", " 3", " 4"]
    assert items[0].label == 3

    limited = eval_mc.load_mc_task_from_bundle("sciq", tmp_path, limit=1)
    assert len(limited) == 1

    # Fallback to sciq.jsonl (validation) when sciq_test.jsonl is absent.
    (tmp_path / "sciq_test.jsonl").unlink()
    items = eval_mc.load_mc_task_from_bundle("sciq", tmp_path)
    assert len(items) == 2 and items[0].context == "Support text.\nQuestion: Q1?\nAnswer:"


def test_sciq_bundle_validation_errors(tmp_path: Path):
    _write_jsonl(
        tmp_path / "sciq.jsonl",
        [{"context": "c", "choices": [" a", " b"], "label": 5}],
    )
    with pytest.raises(ValueError, match="out of range"):
        eval_mc.load_mc_task_from_bundle("sciq", tmp_path)

    # A malformed preferred sciq_test.jsonl raises even when sciq.jsonl is valid.
    _write_jsonl(
        tmp_path / "sciq.jsonl",
        [{"context": "c", "choices": [" a", " b"], "label": 0}],
    )
    _write_jsonl(
        tmp_path / "sciq_test.jsonl",
        [{"context": "c", "choices": [" a", " b"], "label": 7}],
    )
    with pytest.raises(ValueError, match="out of range"):
        eval_mc.load_mc_task_from_bundle("sciq", tmp_path)

    (tmp_path / "sciq.jsonl").unlink()
    (tmp_path / "sciq_test.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="sciq"):
        eval_mc.load_mc_task_from_bundle("sciq", tmp_path)


def test_sciq_hf_loader_matches_lm_eval_prompt(monkeypatch):
    rows = [
        {
            "support": "  Darwin proposed evolution.  ",
            "question": "Who proposed natural selection?",
            "distractor1": "Linnaeus",
            "distractor2": "Shaw",
            "distractor3": "Scopes",
            "correct_answer": "darwin",
        },
        {
            "support": "",
            "question": "Empty support?",
            "distractor1": "a",
            "distractor2": "b",
            "distractor3": "c",
            "correct_answer": "d",
        },
    ]

    def handler(repo, args, kwargs):
        assert repo == "allenai/sciq"
        # harness evaluates sciq on test_split when defined (sciq.yaml sets
        # test_split: test; ConfigurableTask.eval_docs prefers test_docs)
        assert kwargs.get("split") == "test"
        return rows

    _install_fake_datasets(monkeypatch, handler)
    items = eval_mc.load_mc_task("sciq")
    assert len(items) == 2
    # lm-eval-harness: doc_to_text = "{{support.lstrip()}}\nQuestion: {{question}}\nAnswer:"
    # (lstrip only: trailing support whitespace is preserved, matching the harness)
    assert items[0].context == "Darwin proposed evolution.  \nQuestion: Who proposed natural selection?\nAnswer:"
    assert items[0].choices == [" Linnaeus", " Shaw", " Scopes", " darwin"]
    assert items[0].label == 3  # doc_to_target: 3 (correct_answer last, deterministic)
    assert items[1].context == "\nQuestion: Empty support?\nAnswer:"
    assert items[1].label == 3

    limited = eval_mc.load_mc_task("sciq", limit=1)
    assert len(limited) == 1


# ---------------------------------------------------------------------------
# arc_challenge
# ---------------------------------------------------------------------------


def test_arc_challenge_bundle_prefers_test_split(tmp_path: Path):
    _write_jsonl(
        tmp_path / "arc_challenge.jsonl",
        [{"context": "Question: V?\nAnswer:", "choices": [" a", " b"], "label": 0}],
    )
    _write_jsonl(
        tmp_path / "arc_challenge_test.jsonl",
        [
            {"context": "Question: T1?\nAnswer:", "choices": [" x", " y", " z", " w"], "label": 2},
            {"context": "Question: T2?\nAnswer:", "choices": [" x", " y", " z", " w"], "label": 0},
        ],
    )
    items = eval_mc.load_mc_task_from_bundle("arc_challenge", tmp_path)
    assert len(items) == 2  # test split preferred, matching arc_easy behavior
    assert items[0].context == "Question: T1?\nAnswer:"
    assert items[0].label == 2

    (tmp_path / "arc_challenge_test.jsonl").unlink()
    items = eval_mc.load_mc_task_from_bundle("arc_challenge", tmp_path)
    assert len(items) == 1 and items[0].context == "Question: V?\nAnswer:"


def test_arc_challenge_hf_loader_label_mapping_and_skip(monkeypatch):
    rows = [
        {
            "question": "Which rolls farthest?",
            "choices": {"text": ["Group them.", "Change height.", "Record details."], "label": ["A", "B", "C"]},
            "answerKey": "B",
        },
        {
            "question": "Bad key row",
            "choices": {"text": ["Only."], "label": ["A"]},
            "answerKey": "Z",  # not in labels -> skipped, matching existing arc loader
        },
    ]

    def handler(repo, args, kwargs):
        assert repo == "allenai/ai2_arc"
        assert args == ("ARC-Challenge",)
        assert kwargs.get("split") == "test"
        return rows

    _install_fake_datasets(monkeypatch, handler)
    items = eval_mc.load_mc_task("arc_challenge")
    assert len(items) == 1
    assert items[0].context == "Question: Which rolls farthest?\nAnswer:"
    assert items[0].choices == [" Group them.", " Change height.", " Record details."]
    assert items[0].label == 1


# ---------------------------------------------------------------------------
# lambada
# ---------------------------------------------------------------------------


def test_lambada_bundle_loading_prefers_openai_file(tmp_path: Path):
    _write_jsonl(
        tmp_path / "lambada_openai.jsonl",
        [
            {"context": "The cat sat on the", "target": " mat"},
            {"context": "He opened the", "target": " door"},
        ],
    )
    _write_jsonl(
        tmp_path / "lambada.jsonl",
        [{"context": "Alt context", "target": " word"}],
    )
    items = eval_mc.load_gen_task_from_bundle("lambada", tmp_path)
    assert len(items) == 2  # lambada_openai.jsonl preferred
    assert items[0].context == "The cat sat on the"
    assert items[0].target == " mat"

    limited = eval_mc.load_gen_task_from_bundle("lambada", tmp_path, limit=1)
    assert len(limited) == 1

    (tmp_path / "lambada_openai.jsonl").unlink()
    items = eval_mc.load_gen_task_from_bundle("lambada", tmp_path)
    assert len(items) == 1 and items[0].context == "Alt context"


def test_lambada_bundle_validation_errors(tmp_path: Path):
    _write_jsonl(tmp_path / "lambada_openai.jsonl", [{"context": "c"}])
    with pytest.raises(ValueError, match="'context' and 'target'"):
        eval_mc.load_gen_task_from_bundle("lambada", tmp_path)

    _write_jsonl(tmp_path / "lambada_openai.jsonl", [{"context": "c", "target": ""}])
    with pytest.raises(ValueError, match="empty 'target'"):
        eval_mc.load_gen_task_from_bundle("lambada", tmp_path)

    (tmp_path / "lambada_openai.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="lambada"):
        eval_mc.load_gen_task_from_bundle("lambada", tmp_path)


def test_lambada_hf_loader_split_semantics(monkeypatch):
    rows = [
        {"text": "The cat sat on the mat"},
        {"text": "In my palm is a clear stone"},
        {"text": "a  b"},  # double space: harness split(' ') keeps the empty piece
    ]

    def handler(repo, args, kwargs):
        assert repo == "EleutherAI/lambada_openai"
        assert kwargs.get("split") == "test"
        return rows

    _install_fake_datasets(monkeypatch, handler)
    items = eval_mc.load_gen_task("lambada")
    assert len(items) == 3
    # lm-eval-harness: doc_to_text = text.split(' ')[:-1] joined, doc_to_target = ' ' + last
    assert items[0].context == "The cat sat on the"
    assert items[0].target == " mat"
    assert items[1].context == "In my palm is a clear"
    assert items[1].target == " stone"
    assert items[2].context == "a "
    assert items[2].target == " b"


def test_lambada_hf_loader_fallback_repo_warns(monkeypatch):
    def handler(repo, args, kwargs):
        if repo == "EleutherAI/lambada_openai":
            raise RuntimeError("offline")
        assert repo == "cimec/lambada"
        assert args == ("en",)
        return [{"text": "fallback works here"}]

    _install_fake_datasets(monkeypatch, handler)
    with pytest.warns(RuntimeWarning, match="fell back to cimec/lambada"):
        items = eval_mc.load_gen_task("lambada")
    assert len(items) == 1
    assert items[0].context == "fallback works"
    assert items[0].target == " here"


def test_lambada_hf_loader_primary_repo_no_warning(monkeypatch):
    def handler(repo, args, kwargs):
        assert repo == "EleutherAI/lambada_openai"
        return [{"text": "primary source row"}]

    _install_fake_datasets(monkeypatch, handler)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any RuntimeWarning would fail the test
        items = eval_mc.load_gen_task("lambada")
    assert len(items) == 1
    assert items[0].target == " row"


def test_load_gen_task_rejects_unknown_task():
    with pytest.raises(ValueError, match="Unknown generative task"):
        eval_mc.load_gen_task("sciq")


# ---------------------------------------------------------------------------
# generative scoring semantics (CPU, tiny model)
# ---------------------------------------------------------------------------


def _reference_gen_scores(model, tok, items, max_seq_len=64):
    """Independent per-item reference: teacher-forced argmax match + continuation NLL."""
    accs, nlls = [], []
    for item in items:
        ctx_ids = tok.encode(item.context, add_special_tokens=False)
        full_ids = tok.encode(item.context + item.target, add_special_tokens=False)
        if full_ids[: len(ctx_ids)] != ctx_ids:
            full_ids = ctx_ids + tok.encode(item.target, add_special_tokens=False)
        start = len(ctx_ids)
        inp = torch.tensor(full_ids[:-1], dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            logits = model(inp).logits[0].float()
        tgt = torch.tensor(full_ids[1:], dtype=torch.long)
        comp_logits = logits[start - 1 :]
        log_probs = torch.log_softmax(comp_logits, dim=-1)
        nll = -float(log_probs.gather(-1, tgt[start - 1 :].unsqueeze(-1)).sum().item())
        greedy = bool((comp_logits.argmax(dim=-1) == tgt[start - 1 :]).all().item())
        accs.append(greedy)
        nlls.append(nll)
    return accs, nlls


def test_evaluate_gen_task_matches_reference():
    torch.manual_seed(0)
    tok = _CharTokenizer()
    model = _ToyLM(tok.vocab_size, seed=1).eval()
    items = [
        eval_mc.GenItem(context="The cat sat on the", target=" mat"),
        eval_mc.GenItem(context="He opened the", target=" door"),
        eval_mc.GenItem(context="She read a", target=" book"),
        eval_mc.GenItem(context="ab", target=" c"),
    ]
    res = eval_mc.evaluate_gen_task(
        model, tok, "lambada", items, torch.device("cpu"), 64, None, nullcontext,
        batch_size=2, max_tokens_per_batch=256,
    )
    accs, nlls = _reference_gen_scores(model, tok, items)
    assert res["kind"] == "generative"
    assert res["n"] == len(items)
    assert res["n_scored"] == len(items)
    assert res["acc"] == pytest.approx(sum(accs) / len(accs))
    expected_ppl = math.exp(sum(nlls) / len(nlls))
    assert res["ppl"] == pytest.approx(expected_ppl, rel=1e-5)
    assert res["mean_target_nll"] == pytest.approx(sum(nlls) / len(nlls), rel=1e-5)


def test_evaluate_gen_task_unscorable_items():
    tok = _CharTokenizer()
    model = _ToyLM(tok.vocab_size, seed=2).eval()
    items = [
        eval_mc.GenItem(context="The cat", target=" sat"),
        eval_mc.GenItem(context="", target=""),  # tokenizes to nothing -> unscorable
    ]
    res = eval_mc.evaluate_gen_task(
        model, tok, "lambada", items, torch.device("cpu"), 64, None, nullcontext
    )
    assert res["n"] == 2
    assert res["n_scored"] == 1  # empty item excluded from ppl
    assert 0.0 <= res["acc"] <= 0.5  # unscorable counts as acc failure
    assert math.isfinite(res["ppl"])


def test_nll_to_ppl_overflow_clamp():
    """math.exp overflows above ~709.78; the clamp must return inf instead of raising."""
    assert eval_mc._nll_to_ppl(800.0) == float("inf")  # reviewer case: mean_nll = 800
    assert eval_mc._nll_to_ppl(709.5) == float("inf")
    assert eval_mc._nll_to_ppl(1000.0) == float("inf")
    assert eval_mc._nll_to_ppl(float("inf")) == float("inf")
    assert eval_mc._nll_to_ppl(709.0) == pytest.approx(math.exp(709.0))
    assert math.isfinite(eval_mc._nll_to_ppl(709.0))
    assert eval_mc._nll_to_ppl(0.0) == pytest.approx(1.0)
    assert eval_mc._nll_to_ppl(-5.0) == pytest.approx(math.exp(-5.0))
    assert math.isnan(eval_mc._nll_to_ppl(float("nan")))


def test_evaluate_gen_task_ppl_overflow_clamped_end_to_end():
    """A hostile model (huge negative target logprobs) must yield ppl=inf, not OverflowError."""

    class _HostileLM(torch.nn.Module):
        """Argmax is always token 1; every other token gets logprob ~ -1000."""

        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.vocab_size = vocab_size

        def forward(self, inp, num_loops=None, return_logits=True, **kw):
            B, T = inp.shape
            logits = torch.zeros(B, T, self.vocab_size)
            logits[:, :, 1] = 1000.0
            return SimpleNamespace(logits=logits)

    tok = _CharTokenizer()
    model = _HostileLM(tok.vocab_size).eval()
    items = [
        eval_mc.GenItem(context="The cat", target=" sat"),
        eval_mc.GenItem(context="He opened", target=" the"),
    ]
    res = eval_mc.evaluate_gen_task(
        model, tok, "lambada", items, torch.device("cpu"), 64, None, nullcontext
    )
    assert res["n_scored"] == 2
    assert res["mean_target_nll"] > 709.0
    assert res["ppl"] == float("inf")
    assert res["acc"] == 0.0  # argmax (token 1) never equals a target char token


def test_evaluate_gen_task_loopcd_kwargs_passed():
    tok = _CharTokenizer()
    model = _ToyLM(tok.vocab_size, seed=3).eval()
    items = [eval_mc.GenItem(context="The cat", target=" sat")]
    eval_mc.evaluate_gen_task(
        model, tok, "lambada", items, torch.device("cpu"), 64, 2, nullcontext,
        loopcd_mode="logits", loopcd_early_loop=1, loopcd_alpha=0.5, loopcd_beta=0.1,
    )
    assert model.seen_loopcd == {
        "loopcd_mode": "logits",
        "loopcd_early_loop": 1,
        "loopcd_alpha": 0.5,
        "loopcd_beta": 0.1,
    }


def test_evaluate_task_sciq_items_with_loopcd():
    """sciq rides the existing MC path; LoopCD kwargs must reach the model."""
    tok = _CharTokenizer()
    model = _ToyLM(tok.vocab_size, seed=4).eval()
    items = [
        eval_mc.MCItem(
            context="Support.\nQuestion: Q?\nAnswer:",
            choices=[" a", " b", " c", " d"],
            label=3,
        )
    ]
    res = eval_mc.evaluate_task(
        model, tok, "sciq", items, torch.device("cpu"), 64, 2, nullcontext,
        batch_size=2, max_tokens_per_batch=256,
        loopcd_mode="logits", loopcd_early_loop=1, loopcd_alpha=0.5, loopcd_beta=0.0,
    )
    assert res["n"] == 1
    assert 0.0 <= res["acc"] <= 1.0 and 0.0 <= res["acc_norm"] <= 1.0
    assert model.seen_loopcd.get("loopcd_mode") == "logits"


# ---------------------------------------------------------------------------
# MEAN aggregation + main() dispatch
# ---------------------------------------------------------------------------


def test_compute_mc_means_excludes_generative():
    results = [
        {"task": "sciq", "kind": "mc", "acc": 0.5, "acc_norm": 0.6},
        {"task": "piqa", "kind": "mc", "acc": 0.7, "acc_norm": 0.8},
        {"task": "lambada", "kind": "generative", "acc": 0.1, "ppl": 42.0},
    ]
    mean_acc, mean_acc_norm = eval_mc.compute_mc_means(results)
    assert mean_acc == pytest.approx(0.6)
    assert mean_acc_norm == pytest.approx(0.7)
    # legacy dicts without a "kind" key still count as MC
    mean_acc2, _ = eval_mc.compute_mc_means([{"acc": 0.3, "acc_norm": 0.4}])
    assert mean_acc2 == pytest.approx(0.3)
    nan_acc, nan_norm = eval_mc.compute_mc_means(
        [{"task": "lambada", "kind": "generative", "acc": 0.1, "ppl": 1.0}]
    )
    assert math.isnan(nan_acc) and math.isnan(nan_norm)


def test_main_dispatch_sciq_and_lambada(tmp_path: Path, monkeypatch, capsys):
    _write_jsonl(
        tmp_path / "sciq.jsonl",
        [
            {
                "context": "S.\nQuestion: Q1?\nAnswer:",
                "choices": [" a", " b", " c", " d"],
                "label": 3,
            }
        ],
    )
    _write_jsonl(
        tmp_path / "lambada_openai.jsonl",
        [{"context": "The cat sat on the", "target": " mat"}],
    )

    tok = _CharTokenizer()
    cfg = SimpleNamespace(
        tokenizer_name="fake",
        use_engram=False,
        max_seq_len=64,
        variant="toy",
        is_looped=False,
        default_num_loops=1,
    )
    monkeypatch.setattr(eval_mc, "get_preset_config", lambda variant: cfg)
    monkeypatch.setattr(eval_mc, "load_qwen_tokenizer", lambda name: tok)
    monkeypatch.setattr(
        eval_mc, "build_model", lambda c, canon_table=None, load_canon_from_tokenizer=True: _ToyLM(tok.vocab_size, seed=5).eval()
    )
    monkeypatch.setattr(
        eval_mc,
        "count_parameters",
        lambda m: {"total_params": 0, "backbone_params": 0, "engram_params": 0},
    )

    summary = eval_mc.main(
        [
            "--tasks",
            "sciq,lambada",
            "--bundle-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
        ]
    )
    out = capsys.readouterr().out
    assert "sciq" in out and "lambada" in out and "MEAN" in out
    assert "ppl=" in out  # generative line reports ppl

    by_task = {r["task"]: r for r in summary["tasks"]}
    assert by_task["sciq"]["kind"] == "mc"
    assert by_task["lambada"]["kind"] == "generative"
    assert "ppl" in by_task["lambada"] and "acc_norm" not in by_task["lambada"]
    # MEAN covers MC tasks only -> equals the single sciq result
    assert summary["mean_acc"] == pytest.approx(by_task["sciq"]["acc"])
    assert summary["mean_acc_norm"] == pytest.approx(by_task["sciq"]["acc_norm"])


def test_main_lambada_only_has_null_mc_mean(tmp_path: Path, monkeypatch, capsys):
    _write_jsonl(
        tmp_path / "lambada_openai.jsonl",
        [{"context": "The cat", "target": " sat"}],
    )
    tok = _CharTokenizer()
    cfg = SimpleNamespace(
        tokenizer_name="fake", use_engram=False, max_seq_len=64,
        variant="toy", is_looped=False, default_num_loops=1,
    )
    monkeypatch.setattr(eval_mc, "get_preset_config", lambda variant: cfg)
    monkeypatch.setattr(eval_mc, "load_qwen_tokenizer", lambda name: tok)
    monkeypatch.setattr(
        eval_mc, "build_model", lambda c, canon_table=None, load_canon_from_tokenizer=True: _ToyLM(tok.vocab_size, seed=6).eval()
    )
    monkeypatch.setattr(
        eval_mc, "count_parameters",
        lambda m: {"total_params": 0, "backbone_params": 0, "engram_params": 0},
    )
    summary = eval_mc.main(
        ["--tasks", "lambada_openai", "--bundle-dir", str(tmp_path), "--device", "cpu", "--dtype", "fp32"]
    )
    out = capsys.readouterr().out
    assert "lambada" in out
    assert "MEAN" not in out  # no MC tasks -> no MC MEAN line
    assert summary["mean_acc"] is None and summary["mean_acc_norm"] is None
    assert summary["tasks"][0]["task"] == "lambada"  # alias normalized


def test_main_rejects_unknown_task(tmp_path: Path, monkeypatch):
    tok = _CharTokenizer()
    cfg = SimpleNamespace(
        tokenizer_name="fake", use_engram=False, max_seq_len=64,
        variant="toy", is_looped=False, default_num_loops=1,
    )
    monkeypatch.setattr(eval_mc, "get_preset_config", lambda variant: cfg)
    monkeypatch.setattr(eval_mc, "load_qwen_tokenizer", lambda name: tok)
    monkeypatch.setattr(
        eval_mc, "build_model", lambda c, canon_table=None, load_canon_from_tokenizer=True: _ToyLM(tok.vocab_size, seed=7).eval()
    )
    monkeypatch.setattr(
        eval_mc, "count_parameters",
        lambda m: {"total_params": 0, "backbone_params": 0, "engram_params": 0},
    )
    with pytest.raises(SystemExit):
        eval_mc.main(["--tasks", "bogus", "--device", "cpu", "--dtype", "fp32"])
