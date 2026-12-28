"""CPU unit tests for eval parity + zero-retrain test-time scaling (swarm Rank #1/#2).

Covers:
  - --bos auto/on/off for Kairo-style and mock HF tokenizers (eval_mc)
  - provenance JSON metadata + truncation/unscored counters
  - --save-preds structure + paired McNemar (incl. mismatched-item guards)
  - per-loop erank / cosine-drift probe (eval_probes.probe_loop_diagnostics)
  - majority-vote self-consistency (eval_reasoning --samples N)
  - loop-count ensemble prob vs logprob (eval_mc --loop-ensemble)
  - cosine-gated LoopCD anchor math + gated-vs-model formula equivalence

All tests run on CPU with tiny mock models/tokenizers; no dataset downloads.
"""

from __future__ import annotations

import json
import math
import string
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import eval_mc
import eval_probes
import eval_reasoning
from model import apply_loopcd_hidden_orthogonal, apply_loopcd_logits


# ---------------------------------------------------------------------------
# mocks
# ---------------------------------------------------------------------------


class _CharTok:
    """Deterministic char-level tokenizer with configurable BOS behavior."""

    def __init__(
        self,
        *,
        bos_token_id: int | None = None,
        add_bos_token: bool = False,
        post_processor_bos: bool = False,
    ) -> None:
        chars = string.printable
        self.char2id = {ch: i + 1 for i, ch in enumerate(chars)}
        self.vocab_size = len(self.char2id) + 1
        self.bos_token_id = bos_token_id
        self.add_bos_token = add_bos_token
        self._post_processor_bos = post_processor_bos

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [self.char2id[ch] for ch in text]
        if add_special_tokens and self.bos_token_id is not None:
            if self.add_bos_token or self._post_processor_bos:
                ids = [self.bos_token_id] + ids
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        id2char = {v: k for k, v in self.char2id.items()}
        return "".join(id2char.get(int(i), "") for i in ids)


class _LogitsToyLM(torch.nn.Module):
    """Tiny causal LM on the logits path (no tok_emb) whose logits may depend on R."""

    def __init__(self, vocab_size: int, d: int = 16, seed: int = 0, r_shift: bool = False) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Embedding(vocab_size, d)
        self.head = torch.nn.Linear(d, vocab_size)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.1)
            self.head.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.1)
            self.head.bias.copy_(torch.randn(vocab_size, generator=g) * 0.1)
        self.r_shift = r_shift
        self.seen_num_loops: list[int | None] = []
        self.seen_input_ids: list[torch.Tensor] = []

    def forward(self, inp, num_loops=None, return_logits=True, **kw):
        self.seen_num_loops.append(num_loops)
        self.seen_input_ids.append(inp.detach().clone())
        h = self.emb(inp)
        logits = self.head(h)
        if self.r_shift and num_loops:
            # deeper loops shift logit mass toward higher token ids
            logits = logits + float(num_loops) * 0.01 * torch.arange(
                logits.shape[-1], dtype=logits.dtype
            )
        return SimpleNamespace(logits=logits)


class _HiddenToyLM(torch.nn.Module):
    """Mock Kairo-style model exposing the hidden scoring path + per-loop exit hiddens."""

    def __init__(self, vocab_size: int, d: int = 8, seed: int = 0, default_loops: int = 4) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.tok_emb = torch.nn.Embedding(vocab_size, d)
        with torch.no_grad():
            self.tok_emb.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.1)
        self.vocab_bias = torch.nn.Parameter(torch.zeros(vocab_size))
        self.cfg = SimpleNamespace(default_num_loops=default_loops)
        self.seen: dict = {}

    def forward(
        self,
        inp,
        num_loops=None,
        return_logits=True,
        return_final_hidden=False,
        return_core_states=False,
        return_exit_hiddens=False,
        targets=None,
        loopcd_mode=None,
        loopcd_early_loop=1,
        loopcd_alpha=0.0,
        loopcd_beta=0.0,
        **kw,
    ):
        self.seen = {
            "num_loops": num_loops,
            "return_final_hidden": return_final_hidden,
            "return_core_states": return_core_states,
            "return_exit_hiddens": return_exit_hiddens,
            "loopcd_mode": loopcd_mode,
            "loopcd_early_loop": loopcd_early_loop,
            "loopcd_alpha": loopcd_alpha,
        }
        R = int(num_loops) if num_loops else int(self.cfg.default_num_loops)
        h = self.tok_emb(inp).float()
        drift = torch.linspace(0.0, 1.0, h.shape[-1]).reshape(1, 1, -1)
        states = [h + (r / max(1, R - 1)) * 0.5 * drift for r in range(R)]
        out = SimpleNamespace()
        out.final_hidden = states[-1]
        if return_core_states:
            out.core_states = states
        if return_exit_hiddens:
            out.exit_hiddens = states
        if targets is not None:
            logits = F.linear(states[-1], self.tok_emb.weight, self.vocab_bias)
            out.final_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
            )
        return out


class _ProbeToyLM(torch.nn.Module):
    """Mock model for probe_loop_diagnostics: loss falls with R, states drift per loop."""

    def __init__(self, d: int = 8, loss_base: float = 4.0, loss_slope: float = 0.5) -> None:
        super().__init__()
        self.d = d
        self.loss_base = loss_base
        self.loss_slope = loss_slope

    def forward(self, x, targets=None, num_loops=None, return_logits=False, return_core_states=False, **kw):
        R = int(num_loops) if num_loops else 4
        B, T = x.shape
        g = torch.Generator().manual_seed(int(x.sum().item()) % 100000)
        base = torch.randn(B, T, self.d, generator=g)
        states = [base + 0.1 * r * torch.ones_like(base) for r in range(R)]
        loss = self.loss_base - self.loss_slope * math.log2(max(1, R))
        return SimpleNamespace(final_loss=torch.tensor(loss), core_states=states)


def _mc_items(n: int = 3, n_choices: int = 4) -> list[eval_mc.MCItem]:
    items = []
    for i in range(n):
        choices = [f" choice{c}" for c in range(n_choices)]
        items.append(eval_mc.MCItem(context=f"Question {i}?", choices=choices, label=i % n_choices))
    return items


def _reasoning_items(targets: list[str]) -> list[eval_reasoning.ReasoningItem]:
    return [
        eval_reasoning.ReasoningItem(
            task="gsm8k", item_id=f"it{i}", prompt=f"p{i}", target=t
        )
        for i, t in enumerate(targets)
    ]


# ---------------------------------------------------------------------------
# --bos auto/on/off
# ---------------------------------------------------------------------------


def test_bos_auto_preserves_legacy_heuristic():
    tok_hf = _CharTok(bos_token_id=2, add_bos_token=True)
    assert eval_mc._resolve_bos_id(tok_hf, "auto") == eval_mc._should_prepend_bos(tok_hf) == 2
    tok_kairo = _CharTok()  # qwen-style: no bos at all
    assert eval_mc._resolve_bos_id(tok_kairo, "auto") is None
    tok_post = _CharTok(bos_token_id=2, add_bos_token=False, post_processor_bos=True)
    assert eval_mc._resolve_bos_id(tok_post, "auto") == 2  # post-processor heuristic


def test_bos_on_forces_bos_when_heuristic_would_skip():
    # bos_token_id exists but neither add_bos_token nor the post-processor adds it,
    # so the auto heuristic returns None; "on" must still force it.
    tok = _CharTok(bos_token_id=2, add_bos_token=False, post_processor_bos=False)
    assert eval_mc._should_prepend_bos(tok) is None
    assert eval_mc._resolve_bos_id(tok, "on") == 2
    ids_auto, _, _ = eval_mc._tokenize_completion(tok, "abc", "de", 32, bos_mode="auto")
    ids_on, _, _ = eval_mc._tokenize_completion(tok, "abc", "de", 32, bos_mode="on")
    assert 2 not in ids_auto
    assert ids_on[0] == 2 and ids_on.count(2) == 1


def test_bos_on_errors_clearly_without_bos_token():
    tok = _CharTok(bos_token_id=None)
    with pytest.raises(ValueError, match="no bos_token_id"):
        eval_mc._resolve_bos_id(tok, "on")


def test_bos_off_strictly_disables_for_hf_style_tokenizer():
    tok = _CharTok(bos_token_id=2, add_bos_token=True)
    ids_auto, _, _ = eval_mc._tokenize_completion(tok, "abc", "de", 32, bos_mode="auto")
    ids_off, _, _ = eval_mc._tokenize_completion(tok, "abc", "de", 32, bos_mode="off")
    assert ids_auto[0] == 2
    assert 2 not in ids_off
    assert eval_mc._resolve_bos_id(tok, "off") is None


def test_bos_off_kairo_style_unchanged():
    tok = _CharTok()  # no bos anywhere
    a = eval_mc._tokenize_completion(tok, "abc", "de", 32, bos_mode="auto")
    b = eval_mc._tokenize_completion(tok, "abc", "de", 32, bos_mode="off")
    assert a == b


def test_bos_invalid_mode_rejected():
    with pytest.raises(ValueError, match="bos_mode"):
        eval_mc._resolve_bos_id(_CharTok(), "sideways")


def test_evaluate_task_bos_modes_end_to_end():
    # bos id 99 = form feed, which never appears in the test texts (avoids
    # colliding with a real character id)
    bos_id = 99
    tok = _CharTok(bos_token_id=bos_id, add_bos_token=True)
    items = _mc_items(2)
    res_auto = eval_mc.evaluate_task(
        _LogitsToyLM(tok.vocab_size, seed=1).eval(), tok, "piqa", items,
        torch.device("cpu"), 64, None, nullcontext, bos_mode="auto",
    )
    res_off = eval_mc.evaluate_task(
        _LogitsToyLM(tok.vocab_size, seed=1).eval(), tok, "piqa", items,
        torch.device("cpu"), 64, None, nullcontext, bos_mode="off",
    )
    assert res_auto["bos_effective"] is True and res_auto["bos_mode"] == "auto"
    assert res_off["bos_effective"] is False and res_off["bos_mode"] == "off"
    # the model actually received BOS-prefixed inputs in on/auto mode and not in off mode
    model_on = _LogitsToyLM(tok.vocab_size, seed=1).eval()
    eval_mc.evaluate_task(
        model_on, tok, "piqa", items, torch.device("cpu"), 64, None, nullcontext, bos_mode="on"
    )
    first_on = model_on.seen_input_ids[0]
    assert bool((first_on == bos_id).any().item())
    assert int(first_on[0, 0].item()) == bos_id
    model_off = _LogitsToyLM(tok.vocab_size, seed=1).eval()
    eval_mc.evaluate_task(
        model_off, tok, "piqa", items, torch.device("cpu"), 64, None, nullcontext, bos_mode="off"
    )
    assert not bool((model_off.seen_input_ids[0] == bos_id).any().item())


# ---------------------------------------------------------------------------
# provenance metadata + CLI backward compatibility
# ---------------------------------------------------------------------------


def test_build_provenance_fields():
    tok = _CharTok(bos_token_id=2, add_bos_token=True)
    prov = eval_mc.build_provenance("on", tok, 2048, ["piqa", "arc_easy"], {"piqa": 100, "arc_easy": 50})
    assert prov["bos_mode"] == "on"
    assert prov["bos_effective"] is True
    assert prov["bos_token_id"] == 2
    assert "repo_sha" in prov and (prov["repo_sha"] is None or isinstance(prov["repo_sha"], str))
    assert prov["max_seq_len"] == 2048
    assert prov["task_set"] == ["piqa", "arc_easy"]
    assert prov["n_per_task"] == {"piqa": 100, "arc_easy": 50}
    prov_off = eval_mc.build_provenance("off", tok, 2048, ["piqa"], {"piqa": 1})
    assert prov_off["bos_effective"] is False and prov_off["bos_token_id"] is None


def test_repo_sha_best_effort():
    sha = eval_mc._repo_sha()
    assert sha is None or (isinstance(sha, str) and len(sha) > 0)


def test_eval_mc_parse_args_new_flags_backward_compatible():
    args = eval_mc.parse_args([])
    assert args.bos == "auto"
    assert args.save_preds == ""
    assert args.mcnemar_compare is None
    assert args.mcnemar_field == "correct"
    assert args.loop_ensemble == ""
    assert args.ensemble_mode == "prob"
    assert args.loopcd_adaptive is False
    assert args.loopcd_tau == pytest.approx(0.3)
    assert args.loopcd_anchor == "auto"
    assert args.probe_loops == ""
    # legacy defaults untouched
    assert args.tasks == eval_mc.DEFAULT_TASKS
    assert args.loopcd_mode == "none"
    assert args.loopcd_early_loop == 1
    assert args.num_loops == 0
    args2 = eval_mc.parse_args(["--bos", "off", "--loop-ensemble", "4,6,8", "--ensemble-mode", "logprob"])
    assert args2.bos == "off" and args2.loop_ensemble == "4,6,8" and args2.ensemble_mode == "logprob"


def test_eval_reasoning_parse_args_new_flags_backward_compatible():
    args = eval_reasoning.parse_args([])
    assert args.samples == 1
    assert args.loopcd_adaptive is False
    assert args.loopcd_tau == pytest.approx(0.3)
    assert args.loopcd_anchor == "auto"
    assert args.temperature == 0.0  # legacy greedy default
    args2 = eval_reasoning.parse_args(["--samples", "8", "--temp", "0.7"])
    assert args2.samples == 8 and args2.temperature == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# truncation / unscored counters
# ---------------------------------------------------------------------------


def test_evaluate_task_truncation_and_unscored_counters():
    tok = _CharTok()
    model = _LogitsToyLM(tok.vocab_size, seed=2).eval()
    items = [
        # context+choice = 3 + 2 = 5 ids > max_seq_len=4 -> left-truncation
        eval_mc.MCItem(context="abc", choices=[" d", " e"], label=0),
        # empty context and empty choices tokenize to nothing -> unscorable
        eval_mc.MCItem(context="", choices=["", ""], label=0),
        eval_mc.MCItem(context="hi", choices=[" yo"], label=0),
    ]
    res = eval_mc.evaluate_task(
        model, tok, "piqa", items, torch.device("cpu"), 4, None, nullcontext,
        collect_preds=True,
    )
    assert res["truncated_count"] >= 1
    assert res["unscored_count"] == 2  # both choices of the empty item
    assert res["items_fully_unscored"] == 1
    preds = res["preds"]
    assert len(preds) == 3
    assert any(preds[0]["truncated_choices"])
    assert preds[1]["scored_choices"] == [False, False]
    assert preds[1]["pred"] == -1 and preds[1]["correct"] is False


def test_evaluate_gen_task_counters():
    tok = _CharTok()
    model = _LogitsToyLM(tok.vocab_size, seed=3).eval()
    items = [
        eval_mc.GenItem(context="abcdefgh", target=" ij"),  # 10 ids > 6 -> truncated
        eval_mc.GenItem(context="", target=""),  # unscorable
        eval_mc.GenItem(context="ab", target=" c"),
    ]
    res = eval_mc.evaluate_gen_task(
        model, tok, "lambada", items, torch.device("cpu"), 6, None, nullcontext
    )
    assert res["truncated_count"] >= 1
    assert res["unscored_count"] == 1
    assert res["n_scored"] == 2
    assert res["bos_mode"] == "auto"


# ---------------------------------------------------------------------------
# save-preds + paired McNemar
# ---------------------------------------------------------------------------


def test_evaluate_task_collect_preds_structure():
    tok = _CharTok()
    model = _LogitsToyLM(tok.vocab_size, seed=4).eval()
    items = _mc_items(3)
    res = eval_mc.evaluate_task(
        model, tok, "piqa", items, torch.device("cpu"), 64, None, nullcontext,
        collect_preds=True,
    )
    preds = res["preds"]
    assert len(preds) == 3
    for i, p in enumerate(preds):
        assert p["idx"] == i
        assert p["gold"] == items[i].label
        assert set(p.keys()) >= {
            "idx", "gold", "pred", "pred_norm", "correct", "correct_norm",
            "loglikelihoods", "loglikelihoods_norm", "scored_choices", "truncated_choices",
        }
        assert len(p["loglikelihoods"]) == len(items[i].choices)
        assert len(p["loglikelihoods_norm"]) == len(items[i].choices)
    acc_from_preds = sum(p["correct"] for p in preds) / len(preds)
    assert acc_from_preds == pytest.approx(res["acc"])
    # without collect_preds nothing leaks into the result
    res2 = eval_mc.evaluate_task(
        model, tok, "piqa", items, torch.device("cpu"), 64, None, nullcontext
    )
    assert "preds" not in res2


def test_save_preds_jsonl_roundtrip(tmp_path):
    rows = [{"task": "piqa", "idx": 0, "gold": 1, "pred": 1, "correct": True,
             "correct_norm": True, "loglikelihoods": [-1.0, -2.0]}]
    path = tmp_path / "preds.jsonl"
    eval_mc.save_preds_jsonl(str(path), rows)
    loaded = eval_probes.load_preds_jsonl(str(path))
    assert loaded == rows


def _write_preds(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_mcnemar_paired_math():
    # b=3 (A right, B wrong), c=1 (A wrong, B right)
    a = [True, True, True, False, True, False]
    b = [False, False, False, True, True, False]
    r = eval_probes.mcnemar_paired(a, b)
    assert r["n"] == 6 and r["b"] == 3 and r["c"] == 1
    assert r["delta"] == pytest.approx((3 - 1) / 6)
    # exact two-sided binomial: 2 * (C(4,0)+C(4,1)) * 0.5^4 = 2*5/16 = 0.625
    assert r["p_exact"] == pytest.approx(0.625)
    chi2 = (abs(3 - 1) - 1.0) ** 2 / 4
    assert r["chi2_corrected"] == pytest.approx(chi2)
    assert r["p_chi2_corrected"] == pytest.approx(math.erfc(math.sqrt(chi2 / 2.0)))
    # no discordance -> p = 1
    r0 = eval_probes.mcnemar_paired([True, False], [True, False])
    assert r0["b"] == 0 and r0["c"] == 0 and r0["p_exact"] == 1.0 and r0["p_chi2_corrected"] == 1.0
    with pytest.raises(ValueError):
        eval_probes.mcnemar_paired([True], [True, False])


def test_mcnemar_compare_files_aligned(tmp_path):
    rows_a = [
        {"task": "piqa", "idx": 0, "gold": 0, "correct": True, "correct_norm": True},
        {"task": "piqa", "idx": 1, "gold": 1, "correct": False, "correct_norm": False},
        {"task": "arc_easy", "idx": 0, "gold": 2, "correct": True, "correct_norm": False},
    ]
    rows_b = [
        {"task": "piqa", "idx": 0, "gold": 0, "correct": False, "correct_norm": True},
        {"task": "piqa", "idx": 1, "gold": 1, "correct": True, "correct_norm": True},
        {"task": "arc_easy", "idx": 0, "gold": 2, "correct": True, "correct_norm": True},
    ]
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write_preds(pa, rows_a)
    _write_preds(pb, rows_b)
    res = eval_mc.mcnemar_compare_files(str(pa), str(pb))
    assert res["n"] == 3 and res["b"] == 1 and res["c"] == 1 and res["delta"] == pytest.approx(0.0)
    assert set(res["per_task"].keys()) == {"piqa", "arc_easy"}
    assert res["per_task"]["piqa"]["n"] == 2
    # correct_norm field selects the other column: piqa/1 and arc_easy/0 flip to c
    res_norm = eval_mc.mcnemar_compare_files(str(pa), str(pb), field="correct_norm")
    assert res_norm["b"] == 0 and res_norm["c"] == 2


def test_mcnemar_mismatched_item_guard(tmp_path):
    rows_a = [{"task": "piqa", "idx": 0, "gold": 0, "correct": True}]
    rows_b = [{"task": "piqa", "idx": 1, "gold": 0, "correct": True}]
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write_preds(pa, rows_a)
    _write_preds(pb, rows_b)
    with pytest.raises(ValueError, match="do not match"):
        eval_mc.mcnemar_compare_files(str(pa), str(pb))
    # gold mismatch on an aligned key
    rows_b2 = [{"task": "piqa", "idx": 0, "gold": 3, "correct": True}]
    _write_preds(pb, rows_b2)
    with pytest.raises(ValueError, match="gold mismatch"):
        eval_mc.mcnemar_compare_files(str(pa), str(pb))
    # duplicate keys
    _write_preds(pb, rows_a + rows_a)
    with pytest.raises(ValueError, match="duplicate"):
        eval_mc.mcnemar_compare_files(str(pa), str(pb))


def test_mcnemar_cli_mode_exits_before_model_load(tmp_path):
    rows = [{"task": "piqa", "idx": 0, "gold": 0, "correct": True, "correct_norm": True}]
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write_preds(pa, rows)
    _write_preds(pb, rows)
    out = eval_mc.main(["--mcnemar-compare", str(pa), str(pb)])
    assert out["n"] == 1 and out["b"] == 0 and out["c"] == 0
    # mismatched sets -> SystemExit with a clear message
    _write_preds(pb, [{"task": "piqa", "idx": 5, "gold": 0, "correct": True}])
    with pytest.raises(SystemExit):
        eval_mc.main(["--mcnemar-compare", str(pa), str(pb)])


# ---------------------------------------------------------------------------
# per-loop probe: erank + cosine drift + val_loss_by_loop
# ---------------------------------------------------------------------------


def test_probe_loop_diagnostics_basic():
    torch.manual_seed(0)
    model = _ProbeToyLM(d=8, loss_base=4.0, loss_slope=0.5).eval()
    batches = [
        (torch.randint(0, 50, (2, 12)), torch.randint(0, 50, (2, 12))),
        (torch.randint(0, 50, (2, 12)), torch.randint(0, 50, (2, 12))),
    ]
    out = eval_probes.probe_loop_diagnostics(
        model, batches, torch.device("cpu"), nullcontext, [2, 4, 8]
    )
    assert set(out["val_loss_by_loop"].keys()) == {"2", "4", "8"}
    # loss falls with R -> positive least-squares phi and the L(8) <= L(4) gate passes
    losses = [out["val_loss_by_loop"][k] for k in ("2", "4", "8")]
    assert losses[0] > losses[1] > losses[2]
    assert out["phi_lsq"] > 0
    assert out["monotone_L8_le_L4"] is True
    # per-loop erank within the max-R forward
    assert set(out["erank_by_loop"].keys()) == {str(r) for r in range(8)}
    for v in out["erank_by_loop"].values():
        assert 0.0 < v <= 1.0
    assert set(out["erank_final_by_loop"].keys()) == {"2", "4", "8"}
    # cosine drift across consecutive loops
    assert set(out["cosine_drift_by_loop"].keys()) == {str(r) for r in range(1, 8)}
    for v in out["cosine_drift_by_loop"].values():
        assert -1.0 <= v <= 1.0
    assert out["cosine_to_first_by_loop"]["0"] == pytest.approx(1.0)


def test_probe_erank_matches_eval_mc_reference():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(33, 6, 8, generator=g)
    assert eval_probes.effective_rank(x) == pytest.approx(eval_mc.compute_effective_rank(x))


def test_probe_cosine_drift_detects_parallel_vs_rotated_states():
    class _ParallelStates(torch.nn.Module):
        def forward(self, x, targets=None, num_loops=None, return_logits=False, return_core_states=False, **kw):
            R = int(num_loops or 4)
            B, T = x.shape
            base = torch.randn(B, T, 8)
            # every loop state is a positive scaling of the same direction
            states = [base * float(r + 1) for r in range(R)]
            return SimpleNamespace(final_loss=torch.tensor(1.0), core_states=states)

    class _SignFlipStates(torch.nn.Module):
        def forward(self, x, targets=None, num_loops=None, return_logits=False, return_core_states=False, **kw):
            R = int(num_loops or 4)
            B, T = x.shape
            base = torch.randn(B, T, 8)
            states = [base * (1.0 if r % 2 == 0 else -1.0) for r in range(R)]
            return SimpleNamespace(final_loss=torch.tensor(1.0), core_states=states)

    batches = [(torch.randint(0, 50, (1, 8)), torch.randint(0, 50, (1, 8)))]
    out_par = eval_probes.probe_loop_diagnostics(
        _ParallelStates(), batches, torch.device("cpu"), nullcontext, [4]
    )
    for v in out_par["cosine_drift_by_loop"].values():
        assert v == pytest.approx(1.0, abs=1e-5)
    out_flip = eval_probes.probe_loop_diagnostics(
        _SignFlipStates(), batches, torch.device("cpu"), nullcontext, [4]
    )
    for v in out_flip["cosine_drift_by_loop"].values():
        assert v == pytest.approx(-1.0, abs=1e-5)


def test_probe_requires_batches_and_loops():
    model = _ProbeToyLM()
    with pytest.raises(ValueError):
        eval_probes.probe_loop_diagnostics(model, [], torch.device("cpu"), nullcontext, [4])
    with pytest.raises(ValueError):
        eval_probes.probe_loop_diagnostics(
            model, [(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long))],
            torch.device("cpu"), nullcontext, [],
        )


def test_fit_loop_scaling_least_squares():
    assert eval_probes.fit_loop_scaling_least_squares({4: 3.0}) == 0.0
    decreasing = eval_probes.fit_loop_scaling_least_squares({2: 4.0, 4: 3.0, 8: 2.0})
    increasing = eval_probes.fit_loop_scaling_least_squares({2: 2.0, 4: 3.0, 8: 4.0})
    assert decreasing > 0 and increasing < 0


def test_build_probe_batches_from_mc_items():
    tok = _CharTok(bos_token_id=2, add_bos_token=True)
    items = _mc_items(3)
    batches = eval_mc.build_probe_batches_from_mc_items(tok, items, 64, bos_mode="on")
    assert len(batches) == 3
    x, y = batches[0]
    assert x.shape == y.shape and x.shape[0] == 1
    assert int(x[0, 0].item()) == 2  # BOS prepended under bos_mode="on"
    assert torch.equal(x[0, 1:], y[0, :-1])


# ---------------------------------------------------------------------------
# self-consistency majority vote (eval_reasoning --samples N)
# ---------------------------------------------------------------------------


def test_majority_vote_basic():
    items = _reasoning_items(["42"])
    rounds = [
        ["let me think\n#### 42"],
        ["other reasoning\n#### 42"],
        ["wrong path\n#### 41"],
    ]
    votes = eval_reasoning.vote_sampled_answers("gsm8k", items, rounds)
    assert votes[0]["pred"] == "42"
    assert votes[0]["winner_count"] == 2
    assert votes[0]["tie"] is False
    assert votes[0]["n_valid"] == 3 and votes[0]["n_filtered"] == 0


def test_majority_vote_tie_breaks_to_earliest_round():
    items = _reasoning_items(["42"])
    rounds = [["#### 42"], ["#### 41"]]
    votes = eval_reasoning.vote_sampled_answers("gsm8k", items, rounds)
    assert votes[0]["tie"] is True
    assert votes[0]["pred"] == "42"  # earliest round wins the tie deterministically
    rounds_rev = [["#### 41"], ["#### 42"]]
    votes_rev = eval_reasoning.vote_sampled_answers("gsm8k", items, rounds_rev)
    assert votes_rev[0]["pred"] == "41"


def test_majority_vote_hygiene_filters_abstain():
    items = _reasoning_items(["42"])
    rep_loop = ("this is a repeated line of text\n" * 6) + "#### 99"
    rounds = [
        ["<think>unclosed reasoning with no answer"],  # strip_thinking -> empty
        [rep_loop],  # degenerate repetition loop
        ["clean reasoning\n#### 42"],
    ]
    votes = eval_reasoning.vote_sampled_answers("gsm8k", items, rounds)
    assert votes[0]["pred"] == "42"
    assert votes[0]["n_filtered"] == 2
    assert votes[0]["n_valid"] == 1
    # all rounds filtered -> no vote, scored wrong
    votes_none = eval_reasoning.vote_sampled_answers(
        "gsm8k", items, [["<think>unclosed"], ["<think>also unclosed"]]
    )
    assert votes_none[0]["pred"] is None and votes_none[0]["n_valid"] == 0


def test_score_task_outputs_self_consistency_end_to_end():
    items = _reasoning_items(["42", "7"])
    rounds = [
        ["#### 42", "#### 7"],
        ["#### 42", "#### 8"],
        ["#### 41", "#### 7"],
    ]
    res = eval_reasoning.score_task_outputs_self_consistency(
        "gsm8k", items, rounds, 1.5, save_preds=True
    )
    assert res["samples"] == 3
    assert res["n"] == 2
    assert res["acc"] == pytest.approx(1.0)  # item0: 42 wins 2-1; item1: 7 wins 2-1
    assert res["extract_rate"] == pytest.approx(1.0)
    assert res["n_ties"] == 0 and res["n_no_vote"] == 0
    assert res["mean_winner_votes"] == pytest.approx(2.0)
    assert len(res["predictions"]) == 2
    assert res["predictions"][0]["votes"] == {"42": 2, "41": 1}
    assert len(res["predictions"][0]["samples"]) == 3


def test_vote_sampled_answers_validates_roundShapes():
    items = _reasoning_items(["42"])
    with pytest.raises(ValueError):
        eval_reasoning.vote_sampled_answers("gsm8k", items, [])
    with pytest.raises(ValueError):
        eval_reasoning.vote_sampled_answers("gsm8k", items, [["#### 42", "#### 43"]])


def test_eval_reasoning_main_samples_validation():
    with pytest.raises(SystemExit):
        eval_reasoning.main(["--checkpoint", "x.pt", "--samples", "2"])  # temp 0
    with pytest.raises(SystemExit):
        eval_reasoning.main(["--checkpoint", "x.pt", "--samples", "0"])
    with pytest.raises(SystemExit):
        eval_reasoning.main(
            ["--checkpoint", "x.pt", "--loopcd-adaptive", "--loopcd-mode", "hidden_ortho"]
        )


def test_eval_reasoning_main_samples_orchestration(monkeypatch):
    items = _reasoning_items(["42", "7"])
    cfg = SimpleNamespace(
        variant="test", is_looped=False, default_num_loops=1, max_seq_len=64,
        tokenizer_name="fake",
    )
    monkeypatch.setattr(eval_reasoning, "load_model_from_checkpoint", lambda p, d: (object(), cfg))
    monkeypatch.setattr(eval_reasoning, "load_qwen_tokenizer", lambda name: object())
    monkeypatch.setattr(
        eval_reasoning, "count_parameters",
        lambda m: {"backbone_params": 1, "engram_params": 0, "total_params": 1},
    )
    monkeypatch.setattr(
        eval_reasoning, "load_reasoning_task",
        lambda task, limit=0, seed=0, cache_dir=None: items,
    )
    canned = [["#### 42", "#### 7"], ["#### 42", "#### 8"], ["#### 41", "#### 7"]]
    calls: list[int] = []

    def fake_generate_custom(**kwargs):
        calls.append(len(calls))
        return list(canned[len(calls) - 1])

    monkeypatch.setattr(eval_reasoning, "generate_custom", fake_generate_custom)
    seeds: list[int] = []
    real_manual_seed = torch.manual_seed
    monkeypatch.setattr(torch, "manual_seed", lambda s: (seeds.append(int(s)), real_manual_seed(s))[1])

    summary = eval_reasoning.main(
        ["--checkpoint", "fake.pt", "--tasks", "gsm8k", "--samples", "3", "--temp", "0.7"]
    )
    assert len(calls) == 3  # one generate_custom call per round
    assert len(seeds) == 3 and len(set(seeds)) == 3  # distinct deterministic per-round seeds
    run = summary["runs"][0]
    assert run["samples"] == 3
    task_res = run["tasks"][0]
    assert task_res["samples"] == 3
    assert task_res["acc"] == pytest.approx(1.0)
    assert summary["samples"] == 3


# ---------------------------------------------------------------------------
# loop-count ensemble (prob vs logprob)
# ---------------------------------------------------------------------------


def test_combine_loop_ensemble_prob_vs_logprob_disagree():
    # one run strongly prefers choice A (d=+100), three runs mildly prefer B (d=-1):
    # logprob (magnitude-weighted mean) picks A, prob (saturated softmax mean) picks B.
    lls = [[0.0, -100.0]] + [[-1.0, 0.0]] * 3
    comb_prob = eval_probes.combine_loop_ensemble(lls, "prob")
    comb_logprob = eval_probes.combine_loop_ensemble(lls, "logprob")
    assert eval_probes.argmax_with_exclusions(comb_prob) == 1
    assert eval_probes.argmax_with_exclusions(comb_logprob) == 0
    # logprob mode is exactly the mean of the log-likelihoods
    assert comb_logprob[0] == pytest.approx((0.0 - 1.0 - 1.0 - 1.0) / 4)
    assert comb_logprob[1] == pytest.approx((-100.0 + 0.0 + 0.0 + 0.0) / 4)


def test_combine_loop_ensemble_exclusion_semantics():
    sentinel = -1e9
    # choice 1 unscored at one participating R -> excluded in both modes
    lls = [[-1.0, sentinel], [-2.0, -0.5]]
    for mode in ("prob", "logprob"):
        comb = eval_probes.combine_loop_ensemble(lls, mode)
        assert comb[1] == float("-inf")
        assert eval_probes.argmax_with_exclusions(comb) == 0
    # a run where ALL choices are unscored abstains entirely
    lls_abstain = [[sentinel, sentinel], [-1.0, -2.0]]
    comb = eval_probes.combine_loop_ensemble(lls_abstain, "logprob")
    assert comb[0] == pytest.approx(-1.0) and comb[1] == pytest.approx(-2.0)
    # all runs abstain -> everything excluded, argmax -1
    comb_none = eval_probes.combine_loop_ensemble([[sentinel, sentinel]], "prob")
    assert all(v == float("-inf") for v in comb_none)
    assert eval_probes.argmax_with_exclusions(comb_none) == -1
    with pytest.raises(ValueError):
        eval_probes.combine_loop_ensemble(lls, "median")
    with pytest.raises(ValueError):
        eval_probes.combine_loop_ensemble([[-1.0], [-1.0, -2.0]], "prob")


def test_ensemble_combine_task_preds_identical_runs_reproduce_single_run():
    tok = _CharTok()
    model = _LogitsToyLM(tok.vocab_size, seed=5).eval()
    items = _mc_items(4)
    single = eval_mc.evaluate_task(
        model, tok, "piqa", items, torch.device("cpu"), 64, 4, nullcontext, collect_preds=True
    )
    run_a = dict(single)
    run_a["num_loops"] = 4
    run_b = dict(single)
    run_b["num_loops"] = 4
    for mode in ("prob", "logprob"):
        res, preds = eval_mc.ensemble_combine_task_preds("piqa", [run_a, run_b], mode)
        assert res["acc"] == pytest.approx(single["acc"])
        assert res["acc_norm"] == pytest.approx(single["acc_norm"])
        assert res["ensemble"]["loops"] == [4, 4]
        assert res["ensemble"]["mode"] == mode
        assert len(preds) == len(items)
        assert set(preds[0]["per_loop_loglikelihoods"].keys()) == {"4"}


def test_ensemble_combine_task_preds_loop_dependent_model():
    tok = _CharTok()
    model = _LogitsToyLM(tok.vocab_size, seed=6, r_shift=True).eval()
    items = _mc_items(4)
    runs = []
    for r in (4, 8):
        res_r = eval_mc.evaluate_task(
            model, tok, "piqa", items, torch.device("cpu"), 64, r, nullcontext,
            collect_preds=True,
        )
        res_r["num_loops"] = r
        runs.append(res_r)
    assert model.seen_num_loops == [4, 8]
    res_prob, preds_prob = eval_mc.ensemble_combine_task_preds("piqa", runs, "prob")
    res_log, _ = eval_mc.ensemble_combine_task_preds("piqa", runs, "logprob")
    assert res_prob["n"] == 4 and res_log["n"] == 4
    assert 0.0 <= res_prob["acc"] <= 1.0 and 0.0 <= res_log["acc"] <= 1.0
    assert res_prob["ensemble"]["per_loop"][0]["num_loops"] == 4
    assert res_prob["ensemble"]["per_loop"][1]["num_loops"] == 8
    # combined preds carry per-R log-likelihoods for auditability
    assert set(preds_prob[0]["per_loop_loglikelihoods"].keys()) == {"4", "8"}
    # counters use union semantics and are present
    assert "truncated_count" in res_prob and "unscored_count" in res_prob


# ---------------------------------------------------------------------------
# cosine-gated LoopCD: anchor math + gated-vs-model equivalence
# ---------------------------------------------------------------------------


def test_resolve_early_loop_anchor_math():
    # fixed: passthrough (legacy)
    assert eval_probes.resolve_early_loop(2, 8, "fixed") == 2
    # mid: early_loop = R//2 + 1 (1-based), i.e. early_r = R//2, the #12/#14/#17 fix
    assert eval_probes.resolve_early_loop(1, 4, "mid") == 3  # early_r = 2 = R//2
    assert eval_probes.resolve_early_loop(1, 8, "mid") == 5  # early_r = 4
    assert eval_probes.resolve_early_loop(1, 2, "mid") == 1  # clamped to [1, R-1]
    assert eval_probes.resolve_early_loop(1, 1, "mid") == 1
    # auto resolves like fixed inside eval_probes (callers map auto before calling)
    assert eval_probes.resolve_early_loop(2, 8, "auto") == 2
    # unknown R -> passthrough
    assert eval_probes.resolve_early_loop(2, None, "mid") == 2
    with pytest.raises(ValueError):
        eval_probes.resolve_early_loop(1, 4, "sideways")


def test_eval_mc_effective_early_loop_auto_mapping():
    model = _HiddenToyLM(100, default_loops=4)
    # auto + adaptive -> mid anchor (R//2 + 1 = 3 for R=4)
    assert eval_mc._resolve_effective_early_loop(model, 4, 1, "auto", True) == 3
    # auto + non-adaptive -> fixed (legacy passthrough, backward compatible)
    assert eval_mc._resolve_effective_early_loop(model, 4, 1, "auto", False) == 1
    assert eval_mc._resolve_effective_early_loop(model, 4, 2, "fixed", True) == 2
    assert eval_mc._resolve_effective_early_loop(model, None, 1, "mid", False) == 3  # cfg default R=4


def test_cosine_gated_alpha_math():
    g = torch.Generator().manual_seed(0)
    h = torch.randn(5, 8, generator=g)
    # identical states -> cos~1 (fp32 epsilon) -> alpha_t ~ 0
    a_same = eval_probes.cosine_gated_alpha(h, h.clone(), 0.5, 0.3)
    assert torch.allclose(a_same, torch.zeros_like(a_same), atol=1e-5)
    # orthogonal states -> cos=0 -> alpha_t = alpha0 * min(1, 1/tau)
    ortho = torch.randn(5, 8, generator=g)
    ortho = ortho - (h * ortho).sum(-1, keepdim=True) / (h * h).sum(-1, keepdim=True) * h
    a_ortho = eval_probes.cosine_gated_alpha(h, ortho, 0.5, 0.3)
    assert torch.allclose(a_ortho, torch.full_like(a_ortho, 0.5), atol=1e-5)
    a_ortho_tau2 = eval_probes.cosine_gated_alpha(h, ortho, 0.5, 2.0)
    assert torch.allclose(a_ortho_tau2, torch.full_like(a_ortho_tau2, 0.25), atol=1e-5)
    with pytest.raises(ValueError):
        eval_probes.cosine_gated_alpha(h, ortho, -0.1, 0.3)
    with pytest.raises(ValueError):
        eval_probes.cosine_gated_alpha(h, ortho, 0.5, 0.0)


def _orthogonal_pair(seed: int = 0, shape=(3, 5, 8)):
    g = torch.Generator().manual_seed(seed)
    hf = torch.randn(*shape, generator=g)
    he = torch.randn(*shape, generator=g)
    he = he - (hf * he).sum(-1, keepdim=True) / (hf * hf).sum(-1, keepdim=True) * hf
    return hf, he


def test_gated_hidden_ortho_matches_model_formula_when_saturated():
    hf, he = _orthogonal_pair()
    # orthogonal states + tau=1 -> gate saturates at alpha0 -> exact model.py formula
    gated = eval_probes.apply_loopcd_hidden_orthogonal_gated(hf, he, alpha0=0.5, tau=1.0)
    reference = apply_loopcd_hidden_orthogonal(hf, he, alpha=0.5)
    assert torch.allclose(gated.float(), reference.float(), atol=1e-5)
    # alpha0=0 -> identity; identical states -> identity (gate closed)
    assert torch.equal(
        eval_probes.apply_loopcd_hidden_orthogonal_gated(hf, he, alpha0=0.0, tau=0.3), hf
    )
    assert torch.equal(
        eval_probes.apply_loopcd_hidden_orthogonal_gated(hf, hf.clone(), alpha0=0.5, tau=0.3), hf
    )


def test_gated_logits_matches_model_formula_when_saturated():
    hf, he = _orthogonal_pair(shape=(7, 8))
    g = torch.Generator().manual_seed(1)
    zf = torch.randn(7, 11, generator=g)
    ze = torch.randn(7, 11, generator=g)
    gated = eval_probes.apply_loopcd_logits_gated(zf, ze, hf, he, alpha0=0.5, tau=1.0)
    reference = apply_loopcd_logits(zf, ze, alpha=0.5)
    assert torch.allclose(gated.float(), reference.float(), atol=1e-5)
    # generation shape: (B,1,d) hidden vs (B,V) logits
    hf2, he2 = _orthogonal_pair(shape=(4, 1, 8))
    zf2 = torch.randn(4, 11, generator=g)
    ze2 = torch.randn(4, 11, generator=g)
    gated2 = eval_probes.apply_loopcd_logits_gated(zf2, ze2, hf2, he2, alpha0=0.5, tau=1.0)
    reference2 = apply_loopcd_logits(zf2, ze2, alpha=0.5)
    assert gated2.shape == zf2.shape
    assert torch.allclose(gated2.float(), reference2.float(), atol=1e-5)
    # beta plausibility mask still applies only when for_sampling=True
    masked = eval_probes.apply_loopcd_logits_gated(
        zf, ze, hf, he, alpha0=0.5, tau=1.0, beta=0.5, for_sampling=True
    )
    assert bool((masked == float("-inf")).any())
    unmasked = eval_probes.apply_loopcd_logits_gated(
        zf, ze, hf, he, alpha0=0.5, tau=1.0, beta=0.5, for_sampling=False
    )
    assert not bool((unmasked == float("-inf")).any())


def test_evaluate_task_adaptive_hidden_ortho_end_to_end():
    tok = _CharTok()
    model = _HiddenToyLM(tok.vocab_size, seed=8, default_loops=4).eval()
    items = _mc_items(3)
    # adaptive hidden_ortho: model must run UNCONTRASTED with return_exit_hiddens
    res = eval_mc.evaluate_task(
        model, tok, "piqa", items, torch.device("cpu"), 64, 4, nullcontext,
        loopcd_mode="hidden_ortho", loopcd_alpha=0.5, loopcd_adaptive=True,
        loopcd_tau=0.3, loopcd_anchor="auto", collect_preds=True,
    )
    assert model.seen["return_exit_hiddens"] is True
    assert model.seen["loopcd_mode"] is None  # no fixed-alpha contrast inside the model
    assert 0.0 <= res["acc"] <= 1.0 and len(res["preds"]) == 3
    # invariant: adaptive with alpha0=0 must equal the loopcd=none baseline exactly
    baseline_model = _HiddenToyLM(tok.vocab_size, seed=8, default_loops=4).eval()
    baseline = eval_mc.evaluate_task(
        baseline_model, tok, "piqa", items, torch.device("cpu"), 64, 4, nullcontext,
        collect_preds=True,
    )
    adaptive_zero_model = _HiddenToyLM(tok.vocab_size, seed=8, default_loops=4).eval()
    adaptive_zero = eval_mc.evaluate_task(
        adaptive_zero_model, tok, "piqa", items, torch.device("cpu"), 64, 4, nullcontext,
        loopcd_mode="hidden_ortho", loopcd_alpha=0.0, loopcd_adaptive=True,
        collect_preds=True,
    )
    assert adaptive_zero["acc"] == pytest.approx(baseline["acc"])
    assert adaptive_zero["acc_norm"] == pytest.approx(baseline["acc_norm"])
    # per-item log-likelihoods are bit-identical to the uncontrasted baseline
    assert len(adaptive_zero["preds"]) == len(baseline["preds"])
    for pa, pb in zip(adaptive_zero["preds"], baseline["preds"]):
        assert pa["loglikelihoods"] == pytest.approx(pb["loglikelihoods"])
        assert pa["pred"] == pb["pred"]


def test_evaluate_task_anchor_mid_reaches_model_kwargs():
    tok = _CharTok()
    model = _HiddenToyLM(tok.vocab_size, seed=9, default_loops=4).eval()
    items = _mc_items(2)
    eval_mc.evaluate_task(
        model, tok, "piqa", items, torch.device("cpu"), 64, 4, nullcontext,
        loopcd_mode="hidden_ortho", loopcd_alpha=0.5, loopcd_anchor="mid",
    )
    # R=4 mid anchor -> early_loop = R//2 + 1 = 3 (1-based), the off-by-one fix
    assert model.seen["loopcd_mode"] == "hidden_ortho"
    assert model.seen["loopcd_early_loop"] == 3
    # legacy fixed anchor passes --loopcd-early-loop through unchanged
    model2 = _HiddenToyLM(tok.vocab_size, seed=9, default_loops=4).eval()
    eval_mc.evaluate_task(
        model2, tok, "piqa", items, torch.device("cpu"), 64, 4, nullcontext,
        loopcd_mode="hidden_ortho", loopcd_alpha=0.5, loopcd_early_loop=2,
        loopcd_anchor="fixed",
    )
    assert model2.seen["loopcd_early_loop"] == 2


def test_evaluate_task_adaptive_requires_valid_mode():
    tok = _CharTok()
    model = _HiddenToyLM(tok.vocab_size, seed=10).eval()
    items = _mc_items(1)
    with pytest.raises(ValueError, match="loopcd_adaptive"):
        eval_mc.evaluate_task(
            model, tok, "piqa", items, torch.device("cpu"), 64, 4, nullcontext,
            loopcd_mode="none", loopcd_adaptive=True,
        )


def test_score_hidden_chunks_adaptive_logits_matches_manual():
    tok = _CharTok()
    model = _HiddenToyLM(tok.vocab_size, seed=11).eval()
    g = torch.Generator().manual_seed(3)
    comp_h = torch.randn(6, 8, generator=g)
    early_h = torch.randn(6, 8, generator=g)
    tgts = torch.randint(0, tok.vocab_size, (6,), generator=g)
    lp_adaptive = eval_mc._score_hidden_chunks(
        comp_h, tgts, model.tok_emb.weight, nullcontext,
        lm_bias=model.vocab_bias, early_comp_h=early_h,
        loopcd_alpha=0.5, loopcd_beta=0.0, loopcd_adaptive=True, loopcd_tau=0.3,
    )
    # manual reference: gated logits contrast then log-softmax gather
    logits = F.linear(comp_h, model.tok_emb.weight, model.vocab_bias)
    early_logits = F.linear(early_h, model.tok_emb.weight, model.vocab_bias)
    guided = eval_probes.apply_loopcd_logits_gated(
        logits, early_logits, comp_h, early_h, alpha0=0.5, tau=0.3
    )
    ref = F.log_softmax(guided.float(), dim=-1).gather(-1, tgts.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp_adaptive, ref, atol=1e-5)
    # adaptive with alpha0=0 equals the plain (no contrast) scoring
    lp_plain = eval_mc._score_hidden_chunks(
        comp_h, tgts, model.tok_emb.weight, nullcontext, lm_bias=model.vocab_bias
    )
    lp_adaptive_zero = eval_mc._score_hidden_chunks(
        comp_h, tgts, model.tok_emb.weight, nullcontext,
        lm_bias=model.vocab_bias, early_comp_h=early_h,
        loopcd_alpha=0.0, loopcd_adaptive=True, loopcd_tau=0.3,
    )
    assert torch.allclose(lp_adaptive_zero, lp_plain, atol=1e-6)


# ---------------------------------------------------------------------------
# eval_mc.main end-to-end with mocked loading (ensemble + save-preds + probe)
# ---------------------------------------------------------------------------


class _MainToyLM(torch.nn.Module):
    """Logits-path mock that also supports targets/core_states for the probe."""

    def __init__(self, vocab_size: int, d: int = 8, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Embedding(vocab_size, d)
        self.head = torch.nn.Linear(d, vocab_size)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.1)
            self.head.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.1)
            self.head.bias.copy_(torch.randn(vocab_size, generator=g) * 0.1)

    def forward(self, inp, num_loops=None, return_logits=True, targets=None,
                return_core_states=False, **kw):
        h = self.emb(inp)
        logits = self.head(h)
        out = SimpleNamespace(logits=logits)
        if targets is not None:
            out.final_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1)
            )
        if return_core_states:
            R = int(num_loops) if num_loops else 4
            out.core_states = [h + 0.01 * r for r in range(R)]
        return out


def _mock_main_loading(monkeypatch, tok, model, items, max_seq_len=64):
    cfg = SimpleNamespace(
        tokenizer_name="fake", max_seq_len=max_seq_len, variant="test",
        is_looped=True, default_num_loops=4,
    )
    monkeypatch.setattr(eval_mc, "load_model_from_checkpoint", lambda p, d: (model, cfg))
    monkeypatch.setattr(eval_mc, "load_qwen_tokenizer", lambda name: tok)
    monkeypatch.setattr(
        eval_mc, "count_parameters",
        lambda m: {"backbone_params": 1, "engram_params": 0, "total_params": 1},
    )
    monkeypatch.setattr(
        eval_mc, "load_mc_task", lambda task, limit=None, bundle_dir=None: items
    )
    return cfg


def test_eval_mc_main_ensemble_save_preds_provenance_probe(monkeypatch, tmp_path):
    tok = _CharTok(bos_token_id=99, add_bos_token=True)
    model = _MainToyLM(tok.vocab_size, seed=21).eval()
    items = _mc_items(3)
    _mock_main_loading(monkeypatch, tok, model, items)
    preds_path = tmp_path / "preds.jsonl"
    out_json = tmp_path / "summary.json"
    summary = eval_mc.main([
        "--checkpoint", "fake.pt", "--tasks", "piqa", "--bos", "on",
        "--loop-ensemble", "4,8", "--ensemble-mode", "prob",
        "--save-preds", str(preds_path), "--out-json", str(out_json),
        "--probe-loops", "2,4",
    ])
    # provenance block
    assert summary["bos_mode"] == "on"
    assert summary["bos_effective"] is True
    assert summary["bos_token_id"] == 99
    assert "repo_sha" in summary
    assert summary["max_seq_len"] == 64
    assert summary["task_set"] == ["piqa"]
    assert summary["n_per_task"] == {"piqa": 3}
    # ensemble metadata + per-task rigor counters
    assert summary["loop_ensemble"] == {"loops": [4, 8], "mode": "prob"}
    task_res = summary["tasks"][0]
    assert task_res["ensemble"]["loops"] == [4, 8]
    assert task_res["kind"] == "mc"
    assert "truncated_count" in task_res and "unscored_count" in task_res
    assert "items_fully_unscored" in task_res
    # save-preds JSONL rows carry the required fields
    rows = eval_probes.load_preds_jsonl(str(preds_path))
    assert len(rows) == 3
    assert set(rows[0].keys()) >= {
        "task", "idx", "gold", "pred", "correct", "correct_norm", "loglikelihoods",
    }
    assert rows[0]["task"] == "piqa"
    assert set(rows[0]["per_loop_loglikelihoods"].keys()) == {"4", "8"}
    # probe ran on the MC-item fallback
    assert "loop_probe" in summary
    assert set(summary["loop_probe"]["val_loss_by_loop"].keys()) == {"2", "4"}
    assert "erank_by_loop" in summary["loop_probe"]
    # out-json round trip
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["bos_mode"] == "on" and loaded["loop_ensemble"]["loops"] == [4, 8]


def test_eval_mc_main_bos_on_without_bos_token_exits(monkeypatch):
    tok = _CharTok(bos_token_id=None)  # kairo-style: no BOS at all
    model = _MainToyLM(tok.vocab_size, seed=22).eval()
    _mock_main_loading(monkeypatch, tok, model, _mc_items(1))
    with pytest.raises(SystemExit, match="no bos_token_id"):
        eval_mc.main(["--checkpoint", "fake.pt", "--tasks", "piqa", "--bos", "on"])


def test_eval_mc_main_adaptive_validation_exits():
    with pytest.raises(SystemExit, match="loopcd-adaptive"):
        eval_mc.main(["--checkpoint", "x.pt", "--loopcd-adaptive", "--loopcd-mode", "none"])


def test_eval_mc_main_plain_path_save_preds_no_ensemble(monkeypatch, tmp_path):
    tok = _CharTok(bos_token_id=99, add_bos_token=True)
    model = _MainToyLM(tok.vocab_size, seed=23).eval()
    items = _mc_items(2)
    _mock_main_loading(monkeypatch, tok, model, items)
    preds_path = tmp_path / "plain_preds.jsonl"
    summary = eval_mc.main([
        "--checkpoint", "fake.pt", "--tasks", "piqa", "--bos", "off",
        "--save-preds", str(preds_path),
    ])
    assert "loop_ensemble" not in summary
    assert summary["bos_mode"] == "off" and summary["bos_effective"] is False
    task_res = summary["tasks"][0]
    assert "preds" not in task_res  # popped into the JSONL file, not the summary
    assert "truncated_count" in task_res and "unscored_count" in task_res
    rows = eval_probes.load_preds_jsonl(str(preds_path))
    assert len(rows) == 2
    assert "per_loop_loglikelihoods" not in rows[0]
    assert rows[0]["task"] == "piqa" and "loglikelihoods" in rows[0]


# ---------------------------------------------------------------------------
# gate regression tests (P0/P1/P2 fixes on 9c38a5d)
# ---------------------------------------------------------------------------


def test_mcnemar_exact_binomial_large_n_no_overflow():
    # P0-1: n=1075 previously crashed with OverflowError / underflowed 0.5**n
    p_near = eval_probes._exact_binomial_two_sided(540, 535)
    assert 0.0 < p_near < 1.0
    assert p_near == pytest.approx(0.9029073124144081, abs=1e-9)
    p_lopsided = eval_probes._exact_binomial_two_sided(100, 975)
    assert 0.0 < p_lopsided < 1e-100  # significant, but never underflows to 0.0
    assert eval_probes._exact_binomial_two_sided(5000, 5000) == 1.0
    p_big = eval_probes._exact_binomial_two_sided(4000, 6000)
    assert 0.0 < p_big < 1e-50
    # small-n cross-check against the direct combinatorial computation
    for b, c in [(3, 1), (1, 1), (0, 5), (10, 2), (7, 7)]:
        n = b + c
        k = min(b, c)
        direct = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))
        assert eval_probes._exact_binomial_two_sided(b, c) == pytest.approx(direct, abs=1e-12)


def test_mcnemar_chi2_continuity_correction_clamps_before_squaring():
    # P0-2: b=1, c=1 previously gave chi2=0.5, p=0.4795; must be chi2=0, p=1
    chi2, p = eval_probes._mcnemar_chi2_corrected(1, 1)
    assert chi2 == 0.0 and p == 1.0
    chi2, p = eval_probes._mcnemar_chi2_corrected(2, 1)  # |2-1|-1 = 0
    assert chi2 == 0.0 and p == 1.0
    chi2, p = eval_probes._mcnemar_chi2_corrected(3, 1)
    assert chi2 == pytest.approx(0.25)
    assert p == pytest.approx(math.erfc(math.sqrt(0.125)))
    r = eval_probes.mcnemar_paired([True, False], [False, True])  # b=1, c=1
    assert r["chi2_corrected"] == 0.0 and r["p_chi2_corrected"] == 1.0


def test_argmax_with_exclusions_nan_guard():
    # P2-11: NaN at index 0 must not win through the best_idx == -1 path
    assert eval_probes.argmax_with_exclusions([float("nan"), -1.0]) == 1
    assert eval_probes.argmax_with_exclusions([float("nan")]) == -1
    assert eval_probes.argmax_with_exclusions([float("-inf"), -2.0, float("nan")]) == 1


class _PlainToyLM(torch.nn.Module):
    """PlainTransformer-style mock: no return_core_states kwarg, no **kw."""

    def __init__(self, vocab_size: int, d: int = 8) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, d)
        self.head = torch.nn.Linear(d, vocab_size)

    def forward(self, input_ids, targets=None, num_loops=None, return_logits=None):
        h = self.emb(input_ids)
        logits = self.head(h)
        out = SimpleNamespace(logits=logits)
        if targets is not None:
            out.loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1)
            )
        return out


def test_probe_capability_guard_rejects_plain_models():
    # P0-3: PlainTransformer / HF-style forwards must fail descriptively, not TypeError
    tok = _CharTok()
    model = _PlainToyLM(tok.vocab_size).eval()
    batches = [(torch.randint(0, 50, (1, 8)), torch.randint(0, 50, (1, 8)))]
    with pytest.raises(ValueError, match="does not support"):
        eval_probes.probe_loop_diagnostics(
            model, batches, torch.device("cpu"), nullcontext, [2, 4]
        )

    class _TypeErrorModel(torch.nn.Module):
        def forward(self, x, **kw):
            raise TypeError("unexpected keyword argument 'return_core_states'")

    with pytest.raises(ValueError, match="rejected the probe forward kwargs"):
        eval_probes.probe_loop_diagnostics(
            _TypeErrorModel(), batches, torch.device("cpu"), nullcontext, [2]
        )


def test_main_probe_loops_exits_cleanly_on_unsupported_model(monkeypatch):
    tok = _CharTok()
    model = _PlainToyLM(tok.vocab_size).eval()
    _mock_main_loading(monkeypatch, tok, model, _mc_items(2))
    with pytest.raises(SystemExit, match="probe-loops"):
        eval_mc.main(["--checkpoint", "fake.pt", "--tasks", "piqa", "--probe-loops", "2,4"])


class _QuadToyLM(_MainToyLM):
    """Quad-RBF v4 flagship mock: tok_emb present but use_quad_rbf_head disables the hidden path."""

    def __init__(self, vocab_size: int, d: int = 8, seed: int = 0) -> None:
        super().__init__(vocab_size, d=d, seed=seed)
        self.tok_emb = self.emb
        self.use_quad_rbf_head = True


def test_quad_rbf_adaptive_logs_effective_false():
    # P1-4: quad-rbf flagships disable use_hidden_path; adaptive must log effective=False
    tok = _CharTok()
    model = _QuadToyLM(tok.vocab_size, seed=31).eval()
    items = _mc_items(2)
    with pytest.warns(RuntimeWarning, match="loopcd_adaptive"):
        res = eval_mc.evaluate_task(
            model, tok, "piqa", items, torch.device("cpu"), 64, 4, nullcontext,
            loopcd_mode="hidden_ortho", loopcd_alpha=0.5, loopcd_adaptive=True,
        )
    assert res["loopcd_adaptive_requested"] is True
    assert res["loopcd_adaptive_effective"] is False


def test_main_summary_adaptive_effective_false_on_quad_rbf(monkeypatch):
    tok = _CharTok()
    model = _QuadToyLM(tok.vocab_size, seed=32).eval()
    _mock_main_loading(monkeypatch, tok, model, _mc_items(2))
    with pytest.warns(RuntimeWarning):
        summary = eval_mc.main([
            "--checkpoint", "fake.pt", "--tasks", "piqa",
            "--loopcd-mode", "hidden_ortho", "--loopcd-alpha", "0.5", "--loopcd-adaptive",
        ])
    assert summary["loopcd_adaptive_requested"] is True
    assert summary["loopcd_adaptive_effective"] is False
    assert summary["loopcd_adaptive"] is False  # effective value, not the request


class _LogitsLoopcdToyLM(torch.nn.Module):
    """Logits-path mock WITH explicit loopcd params (no tok_emb -> no hidden path)."""

    def __init__(self, vocab_size: int, d: int = 8, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Embedding(vocab_size, d)
        self.head = torch.nn.Linear(d, vocab_size)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.1)
            self.head.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.1)
            self.head.bias.copy_(torch.randn(vocab_size, generator=g) * 0.1)
        self.seen_loopcd: dict = {}

    def forward(self, inp, num_loops=None, return_logits=True, loopcd_mode=None,
                loopcd_early_loop=1, loopcd_alpha=0.0, loopcd_beta=0.0, **kw):
        if loopcd_mode is not None:
            self.seen_loopcd = {
                "loopcd_mode": loopcd_mode,
                "loopcd_early_loop": loopcd_early_loop,
                "loopcd_alpha": loopcd_alpha,
            }
        h = self.emb(inp)
        return SimpleNamespace(logits=self.head(h))


def test_score_completion_adaptive_falls_back_without_dropping_loopcd():
    # P1-5: adaptive+hidden_ortho on a logits-path model must warn and still pass
    # fixed-alpha LoopCD kwargs to the model (previously dropped silently)
    tok = _CharTok()
    model = _LogitsLoopcdToyLM(tok.vocab_size, seed=33).eval()
    with pytest.warns(RuntimeWarning, match="falling back to fixed-alpha"):
        sum_lp, norm_lp = eval_mc.score_completion(
            model, tok, "abc", " de", torch.device("cpu"), 64, 2, nullcontext,
            loopcd_mode="hidden_ortho", loopcd_alpha=0.5, loopcd_adaptive=True,
        )
    assert model.seen_loopcd.get("loopcd_mode") == "hidden_ortho"
    assert model.seen_loopcd.get("loopcd_alpha") == 0.5
    assert math.isfinite(sum_lp) and math.isfinite(norm_lp)


def test_probe_batches_winogrande_sentinel_substituted():
    # P1-6: <<<OPT>>> must never leak into probe sequences
    tok = _CharTok()
    item = eval_mc.MCItem(
        context="the cat <<<OPT>>> sat down", choices=[" sleeps", " runs"], label=0
    )
    batches = eval_mc.build_probe_batches_from_mc_items(tok, [item], 64, task="winogrande")
    assert len(batches) == 1
    x, y = batches[0]
    full = x[0].tolist() + [int(y[0, -1].item())]
    decoded = tok.decode(full)
    assert "<<<OPT>>>" not in decoded
    # prefix keeps its trailing space and the choice its leading space, exactly
    # like evaluate_task's prefix + opt concatenation
    assert decoded == "the cat  sleeps sat down"


def test_save_preds_jsonl_rfc8259_and_atomic(tmp_path):
    # P1-7/P2-13: -inf must not serialize as -Infinity; write must be atomic
    path = tmp_path / "preds.jsonl"
    rows = [{
        "task": "piqa", "idx": 0, "gold": 0, "pred": 0, "correct": True,
        "loglikelihoods": [float("-inf"), -1.5, float("nan")],
        "nested": {"vals": [float("inf"), 1.0]},
    }]
    eval_mc.save_preds_jsonl(str(path), rows)
    text = path.read_text(encoding="utf-8")
    assert "Infinity" not in text and "NaN" not in text
    assert not (tmp_path / "preds.jsonl.tmp").exists()  # atomic replace left no tmp

    def _bad_const(x):
        raise ValueError(f"non-RFC-8259 constant {x}")

    loaded = [json.loads(line, parse_constant=_bad_const) for line in text.splitlines()]
    assert loaded[0]["loglikelihoods"] == [None, -1.5, None]
    assert loaded[0]["nested"]["vals"] == [None, 1.0]


def test_ensemble_scored_choices_require_all_participating_runs():
    # P1-7: scored_choices uses all() across participating runs, not any()
    def _pred(scored, lls):
        return {
            "idx": 0, "gold": 0, "pred": 0, "pred_norm": 0, "correct": True,
            "correct_norm": True, "loglikelihoods": lls,
            "loglikelihoods_norm": lls, "scored_choices": scored,
            "truncated_choices": [False] * len(scored),
        }

    run_a = {"num_loops": 4, "acc": 1.0, "acc_norm": 1.0, "seconds": 1.0,
             "truncated_count": 0, "unscored_count": 0,
             "preds": [_pred([True, True], [-1.0, -2.0])]}
    run_b = {"num_loops": 8, "acc": 1.0, "acc_norm": 1.0, "seconds": 1.0,
             "truncated_count": 0, "unscored_count": 1,
             "preds": [_pred([False, True], [-1e9, -0.5])]}
    res, preds = eval_mc.ensemble_combine_task_preds("piqa", [run_a, run_b], "logprob")
    # choice 0 unscored at R=8 -> excluded -> scored_choices[0] False under all()
    assert preds[0]["scored_choices"] == [False, True]
    assert preds[0]["loglikelihoods"][0] == float("-inf")
    # an abstaining run (all choices unscored) does not force exclusion
    run_c = {"num_loops": 6, "acc": 0.0, "acc_norm": 0.0, "seconds": 1.0,
             "truncated_count": 0, "unscored_count": 2,
             "preds": [_pred([False, False], [-1e9, -1e9])]}
    res2, preds2 = eval_mc.ensemble_combine_task_preds("piqa", [run_a, run_c], "logprob")
    assert preds2[0]["scored_choices"] == [True, True]
    assert preds2[0]["loglikelihoods"] == pytest.approx([-1.0, -2.0])


def test_vote_key_math500_canonicalizes_equivalent_forms():
    # P1-9: \frac{1}{2}, 0.5, 1/2 must share one vote key
    k_frac = eval_reasoning._vote_key("math500", "\\frac{1}{2}")
    k_dec = eval_reasoning._vote_key("math500", "0.5")
    k_slash = eval_reasoning._vote_key("math500", "1/2")
    assert k_frac == k_dec == k_slash == "num:0.5"
    assert eval_reasoning._vote_key("math500", "\\frac{1}{3}") == "frac:1/3"


def test_vote_clustering_merges_equivalent_math_answers():
    items = [
        eval_reasoning.ReasoningItem(task="math500", item_id="m0", prompt="p", target="0.5"),
    ]
    rounds = [
        ["reasoning \\boxed{\\frac{1}{2}}"],
        ["reasoning \\boxed{0.5}"],
        ["reasoning \\boxed{1/2}"],
        ["reasoning \\boxed{0.25}"],
    ]
    votes = eval_reasoning.vote_sampled_answers("math500", items, rounds)
    assert votes[0]["winner_count"] == 3  # three equivalent forms cluster together
    assert votes[0]["n_valid"] == 4
    assert votes[0]["pred"] == "\\frac{1}{2}"  # earliest round's representative
    res = eval_reasoning.score_task_outputs_self_consistency("math500", items, rounds, 1.0)
    assert res["acc"] == pytest.approx(1.0)  # voted answer equals target 0.5


def test_vote_clustering_numeric_normalization():
    items = _reasoning_items(["42"])
    rounds = [["#### 42"], ["#### 42.0"], ["#### 42"]]
    votes = eval_reasoning.vote_sampled_answers("gsm8k", items, rounds)
    assert votes[0]["winner_count"] == 3
    assert votes[0]["tie"] is False


class _CountingTok(_CharTok):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.special_encode_calls = 0

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            self.special_encode_calls += 1
        return super().encode(text, add_special_tokens=add_special_tokens)


def test_resolve_bos_id_cached_per_tokenizer():
    # P2-12: the auto heuristic's encode("a") probe runs once per tokenizer, not per item
    tok = _CountingTok(bos_token_id=2, add_bos_token=False, post_processor_bos=True)
    eval_mc._tokenize_completion(tok, "abc", "de", 32, bos_mode="auto")
    eval_mc._tokenize_completion(tok, "fgh", "ij", 32, bos_mode="auto")
    eval_mc._tokenize_completion(tok, "klm", "no", 32, bos_mode="auto")
    assert tok.special_encode_calls == 1  # single cached probe, not 3


class _TemplateBosTok(_CharTok):
    """Tokenizer whose chat template injects a literal <bos> into the text."""

    def __init__(self, **kw):
        super().__init__(bos_token_id=2, **kw)

    def encode(self, text, add_special_tokens=False):
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<bos>", i):
                ids.append(2)
                i += len("<bos>")
            else:
                ids.extend(super().encode(text[i], add_special_tokens=False))
                i += 1
        return ids

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        return "<bos>" + messages[0]["content"] + "<eos>"


def test_bos_off_strips_template_injected_bos():
    # P2-12: --bos off --chatml on a Gemma-style template must really remove BOS
    tok = _TemplateBosTok()
    ctx = eval_mc._format_chatml_context("hello", tokenizer=tok)
    assert ctx.startswith("<bos>")
    ids_on, _, _ = eval_mc._tokenize_completion(tok, ctx, " world", 64, bos_mode="on")
    ids_off, _, _ = eval_mc._tokenize_completion(tok, ctx, " world", 64, bos_mode="off")
    assert ids_on[0] == 2 and ids_on.count(2) == 1
    assert 2 not in ids_off


def test_evaluate_gen_task_threads_adaptive_loopcd():
    # P1-8: evaluate_gen_task must honor --loopcd-adaptive/tau/anchor
    tok = _CharTok()
    model = _HiddenToyLM(tok.vocab_size, seed=41, default_loops=4).eval()
    items = [
        eval_mc.GenItem(context="the cat", target=" sat"),
        eval_mc.GenItem(context="he ran", target=" fast"),
    ]
    res = eval_mc.evaluate_gen_task(
        model, tok, "lambada", items, torch.device("cpu"), 64, 4, nullcontext,
        loopcd_mode="hidden_ortho", loopcd_alpha=0.5, loopcd_adaptive=True,
        loopcd_tau=0.3, loopcd_anchor="auto",
    )
    assert model.seen["return_exit_hiddens"] is True
    assert model.seen["loopcd_mode"] is None
    assert res["loopcd_adaptive_requested"] is True
    assert res["loopcd_adaptive_effective"] is True
    # quad-rbf flagship: effective False + explicit warning
    qmodel = _QuadToyLM(tok.vocab_size, seed=41).eval()
    with pytest.warns(RuntimeWarning, match="loopcd_adaptive"):
        qres = eval_mc.evaluate_gen_task(
            qmodel, tok, "lambada", items, torch.device("cpu"), 64, 4, nullcontext,
            loopcd_mode="hidden_ortho", loopcd_alpha=0.5, loopcd_adaptive=True,
        )
    assert qres["loopcd_adaptive_requested"] is True
    assert qres["loopcd_adaptive_effective"] is False


def test_evaluate_loop_scaling_threads_anchor_and_adaptive():
    # P1-8: loop scaling must resolve the anchor per R and thread adaptive flags
    tok = _CharTok()
    items = _mc_items(3)
    model = _HiddenToyLM(tok.vocab_size, seed=42, default_loops=4).eval()
    out = eval_mc.evaluate_loop_scaling(
        model, tok, [4], torch.device("cpu"), 64, nullcontext,
        fallback_task="piqa", fallback_items=items,
        loopcd_mode="hidden_ortho", loopcd_alpha=0.5, loopcd_anchor="mid",
    )
    # mid anchor at R=4 -> early_loop = R//2 + 1 = 3 reaches the model
    assert model.seen["loopcd_early_loop"] == 3
    assert out["loopcd_adaptive_requested"] is False
    assert out["loopcd_adaptive_effective"] is False
    model2 = _HiddenToyLM(tok.vocab_size, seed=42, default_loops=4).eval()
    out2 = eval_mc.evaluate_loop_scaling(
        model2, tok, [4], torch.device("cpu"), 64, nullcontext,
        fallback_task="piqa", fallback_items=items,
        loopcd_mode="hidden_ortho", loopcd_alpha=0.5, loopcd_adaptive=True,
    )
    assert out2["loopcd_adaptive_requested"] is True
    assert out2["loopcd_adaptive_effective"] is True


def test_loopcd_adaptive_effective_helper():
    # P1-4 (eval_reasoning): capability helper must distinguish capable models
    assert eval_reasoning._loopcd_adaptive_effective(object(), 4, "logits", True) is False
    assert eval_reasoning._loopcd_adaptive_effective(object(), 4, "hidden_ortho", True) is False
    assert eval_reasoning._loopcd_adaptive_effective(object(), None, "logits", True) is False
    assert eval_reasoning._loopcd_adaptive_effective(object(), 4, "logits", False) is False

    class _GenCapable(torch.nn.Module):
        use_quad_rbf_head = False

        def forward(self, inp, num_loops=None, return_logits=True,
                    return_final_hidden=False, loopcd_mode=None, **kw):
            return SimpleNamespace(
                logits=torch.zeros(inp.shape[0], inp.shape[1], 10), final_hidden=None
            )

        def _project_logits_from_emb(self, h):
            return h

    assert eval_reasoning._loopcd_adaptive_effective(_GenCapable(), 4, "logits", True) is True

    class _QuadGen(_GenCapable):
        use_quad_rbf_head = True

    assert eval_reasoning._loopcd_adaptive_effective(_QuadGen(), 4, "logits", True) is False


def test_eval_reasoning_main_logs_adaptive_requested_vs_effective(monkeypatch):
    # P1-4/P1-10: runs log requested vs effective adaptive + the effective anchor
    items = _reasoning_items(["42"])
    cfg = SimpleNamespace(
        variant="test", is_looped=True, default_num_loops=4, max_seq_len=64,
        tokenizer_name="fake",
    )

    class _NoHiddenModel:
        def forward(self, inp, num_loops=None, return_logits=True, **kw):
            return SimpleNamespace(logits=torch.zeros(inp.shape[0], inp.shape[1], 10))

    monkeypatch.setattr(
        eval_reasoning, "load_model_from_checkpoint", lambda p, d: (_NoHiddenModel(), cfg)
    )
    monkeypatch.setattr(eval_reasoning, "load_qwen_tokenizer", lambda name: object())
    monkeypatch.setattr(
        eval_reasoning, "count_parameters",
        lambda m: {"backbone_params": 1, "engram_params": 0, "total_params": 1},
    )
    monkeypatch.setattr(
        eval_reasoning, "load_reasoning_task",
        lambda task, limit=0, seed=0, cache_dir=None: items,
    )
    monkeypatch.setattr(eval_reasoning, "generate_custom", lambda **kw: ["#### 42"])
    summary = eval_reasoning.main([
        "--checkpoint", "fake.pt", "--tasks", "gsm8k",
        "--loopcd-mode", "logits", "--loopcd-alpha", "0.5", "--loopcd-adaptive",
    ])
    run = summary["runs"][0]
    assert run["loopcd_adaptive_requested"] is True
    assert run["loopcd_adaptive_effective"] is False
    assert run["loopcd_adaptive"] is False
    assert run["loopcd_early_loop_effective"] == 3  # auto+adaptive -> mid anchor R//2+1


def test_hf_supports_min_p_guard():
    assert eval_reasoning._hf_supports_min_p(
        SimpleNamespace(generation_config=SimpleNamespace(min_p=0.1))
    ) is True
    assert eval_reasoning._hf_supports_min_p(
        SimpleNamespace(generation_config=SimpleNamespace())
    ) is False
    assert eval_reasoning._hf_supports_min_p(SimpleNamespace()) is False


def test_eval_reasoning_hf_summary_reports_effective_temperature(monkeypatch):
    # P1-10: --hf-model --samples 1 --temp 0.7 must report temperature 0.0 (greedy),
    # and sampling knobs (top-k / rep-penalty / min-p) must reach generate_hf when N>1
    items = _reasoning_items(["42"])
    fake_transformers = types.ModuleType("transformers")

    class _FakeTok:
        chat_template = None

    class _FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

    fake_transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda *a, **k: _FakeTok()
    )
    fake_transformers.AutoModelForCausalLM = SimpleNamespace(
        from_pretrained=lambda *a, **k: _FakeModel()
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(
        eval_reasoning, "load_reasoning_task",
        lambda task, limit=0, seed=0, cache_dir=None: items,
    )
    captured: list[dict] = []

    def fake_generate_hf(**kwargs):
        captured.append(dict(kwargs))
        return ["#### 42"]

    monkeypatch.setattr(eval_reasoning, "generate_hf", fake_generate_hf)
    summary = eval_reasoning.main([
        "--hf-model", "fake/model", "--tasks", "gsm8k", "--samples", "1", "--temp", "0.7",
    ])
    assert summary["temperature"] == 0.0  # effective: greedy despite --temp 0.7
    assert summary["temperature_requested"] == pytest.approx(0.7)
    assert captured[0]["temperature"] == 0.0
    # samples>1: sampling activates and the CLI sampling knobs reach generate_hf
    captured.clear()
    summary2 = eval_reasoning.main([
        "--hf-model", "fake/model", "--tasks", "gsm8k", "--samples", "3", "--temp", "0.7",
        "--top-k", "17", "--rep-penalty", "1.2", "--min-p", "0.05",
    ])
    assert summary2["temperature"] == pytest.approx(0.7)
    assert len(captured) == 3
    assert captured[0]["temperature"] == pytest.approx(0.7)
    assert captured[0]["top_k"] == 17
    assert captured[0]["repetition_penalty"] == pytest.approx(1.2)
    assert captured[0]["min_p"] == pytest.approx(0.05)
