"""Tier-1 RL/eval regression tests (CPU-only, fast, deterministic).

Covers the behaviors added/changed across the tier-1 RL-eval surface:
reasoning_tasks think_mode, train_grpo strict eval_task drop / unclosed-think
unmask / CISPO lower-clip guard / chat anchor, eval_reasoning unclosed-think
salvage + quote echo, eval_mc quad-projection guard + offline ensemble,
eval_chat_smoke --gate, chat decoding defaults + web POST, merge_wise_ft
PLE-gate decoupling, generate_rft_rollouts stratification + think_mode, and
bash -n on scripts/run_stage34_v3.sh.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import urllib.request
import warnings
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import chat  # noqa: E402
import eval_chat_smoke  # noqa: E402
import eval_mc  # noqa: E402
import eval_reasoning  # noqa: E402
import merge_wise_ft  # noqa: E402
import reasoning_tasks  # noqa: E402
import train_grpo  # noqa: E402
from config import ModelConfig  # noqa: E402
from model import build_model  # noqa: E402

import generate_rft_rollouts as rft  # noqa: E402


# ---------------------------------------------------------------------------
# tiny model / tokenizer helpers (CPU-fast)
# ---------------------------------------------------------------------------


class DummyTokenizer:
    """Tiny fake tokenizer matching the ChatML interface chat.py uses."""

    IM_START = 60
    IM_END = 61
    EOT = 62
    eos_token_id = 62
    unk_token_id = None

    _SPECIALS = {"<|im_start|>": IM_START, "<|im_end|>": IM_END, "<|endoftext|>": EOT}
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
                out.append(chr(ord("a") + ((tid - 1) % 26)))
        return "".join(out)


def _tiny_cfg() -> ModelConfig:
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


def _save_tiny_ckpt(path: Path) -> ModelConfig:
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    m = build_model(cfg, load_canon_from_tokenizer=False)
    m.eval()
    torch.save({"config": cfg.to_dict(), "model_state_dict": m.state_dict(), "step": 0}, path)
    return cfg


# ---------------------------------------------------------------------------
# reasoning_tasks: think_mode contract
# ---------------------------------------------------------------------------


def test_think_mode_none_accepts_plain_answer():
    # think_mode=none: a clean plain `#### N` tail earns format_ok without think tags.
    fmt_ok, unclosed, _ = reasoning_tasks.analyze_think_format(
        "gsm8k", "2 + 2 = 4.\n#### 4", think_mode="none"
    )
    assert fmt_ok is True and unclosed is False
    # legacy optional mode does NOT award format_ok to a think-free response.
    fmt_ok_opt, _, _ = reasoning_tasks.analyze_think_format(
        "gsm8k", "2 + 2 = 4.\n#### 4", think_mode="optional"
    )
    assert fmt_ok_opt is False


def test_think_mode_required_gates_correctness_reward():
    # A correct bare answer under think_mode=required must not collect +1.00.
    rb = reasoning_tasks.score_grpo_response(
        "gsm8k", "2+2=4\n#### 4", target="4", think_mode="required"
    )
    assert rb.correct is True  # honesty metric still records true correctness
    assert rb.correct_reward == 0.0  # but the correctness reward is gated
    # With a valid closed think block the reward is collected.
    rb2 = reasoning_tasks.score_grpo_response(
        "gsm8k", "<think>2+2=4</think>\n#### 4", target="4", think_mode="required"
    )
    assert rb2.correct_reward == 1.0


def test_has_valid_closed_think():
    # think inner text must be meaningful (not a toy 4-char block) and open at the start.
    assert not reasoning_tasks.has_valid_closed_think("<think>abcd</think>\n#### 4")
    assert reasoning_tasks.has_valid_closed_think("<think>2+2=4</think>\n#### 4")
    assert not reasoning_tasks.has_valid_closed_think("#### 4")  # no think
    assert not reasoning_tasks.has_valid_closed_think("<think>abcd\n#### 4")  # unclosed
    assert not reasoning_tasks.has_valid_closed_think("<think>ab</think>#### 4")  # too short
    assert not reasoning_tasks.has_valid_closed_think("<think></think>#### 4")  # empty


def test_analyze_think_format_rejects_unknown_mode():
    with pytest.raises(ValueError, match="think_mode"):
        reasoning_tasks.analyze_think_format("gsm8k", "#### 4", think_mode="bogus")


# ---------------------------------------------------------------------------
# train_grpo: strict eval_task drop
# ---------------------------------------------------------------------------


def test_strict_eval_task_drop_no_default(tmp_path: Path):
    jsonl = tmp_path / "p.jsonl"
    rows = [
        # valid target but NO explicit eval_task -> dropped (never defaulted)
        {"question": "no task?", "target": "5"},
        {"question": "declared?", "target": "5", "eval_task": "gsm8k"},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    pool = train_grpo.VerifiablePromptPool(
        families=("arithmetic",), prompt_jsonl=str(jsonl), seed=0
    )
    assert len(pool.jsonl_prompts) == 1
    assert pool.jsonl_prompts[0].prompt.startswith("declared?")


# ---------------------------------------------------------------------------
# train_grpo: unclosed-think unmask (penalty stays in gradient)
# ---------------------------------------------------------------------------


def _rb(unclosed: bool) -> train_grpo.RewardBreakdown:
    return train_grpo.RewardBreakdown(
        total=0.0, correct=False, correct_reward=0.0, format_ok=False,
        format_reward=0.0, length_penalty=0.0, loop_detected=False,
        unclosed_think=unclosed, loop_penalty=0.0, pred=None,
        think_tokens=4, total_tokens=8,
    )


def test_unclosed_think_unmask_keeps_penalty_in_gradient():
    comp = [1, 2, 3, 4]
    # legacy default True: unclosed think counts as overlong (masked out).
    assert train_grpo.is_overlong_rollout(comp, _rb(True), mask_unclosed_think=True) is True
    # training path False: unclosed think is NOT masked, so its penalty stays in grad.
    assert train_grpo.is_overlong_rollout(comp, _rb(True), mask_unclosed_think=False) is False
    # a clean (closed) rollout is never masked by the unclosed rule either way.
    assert train_grpo.is_overlong_rollout(comp, _rb(False), mask_unclosed_think=True) is False


# ---------------------------------------------------------------------------
# train_grpo: CISPO lower-clip guard
# ---------------------------------------------------------------------------


def test_cispo_lower_clip_guard_warns_unless_allowed():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        train_grpo.parse_args(["--cispo-clip-low", "0.0"])
        assert any("allow-cispo-lower-clip" in str(x.message) for x in w)
    # default 1.0 (safe upper-only) produces no warning.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        train_grpo.parse_args([])
        assert not any("allow-cispo-lower-clip" in str(x.message) for x in w)
    # explicit opt-out silences the warning.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        train_grpo.parse_args(["--cispo-clip-low", "0.0", "--allow-cispo-lower-clip"])
        assert not any("allow-cispo-lower-clip" in str(x.message) for x in w)


def test_cispo_default_is_upper_only():
    args = train_grpo.parse_args([])
    assert args.cispo_clip_low == pytest.approx(1.0)
    assert args.allow_cispo_lower_clip is False


# ---------------------------------------------------------------------------
# train_grpo: chat anchor components
# ---------------------------------------------------------------------------


def test_chat_anchor_rows_load_and_tokenize(tmp_path: Path):
    jl = tmp_path / "anchor.jsonl"
    rows = [
        # messages row: completion is the last ASSISTANT turn within messages.
        {"messages": [{"role": "user", "content": "hi"},
                      {"role": "assistant", "content": "hello there"}]},
        {"prompt": "plain prompt", "completion": "plain completion"},
        {"messages": [{"role": "user", "content": "no assistant turn"}]},  # unusable
        "not a dict",
    ]
    jl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    loaded = train_grpo.load_chat_anchor_rows(jl)
    assert len(loaded) == 2
    tok = DummyTokenizer()
    items = train_grpo.tokenize_chat_anchor_rows(loaded, tok, max_prompt_len=32)
    assert len(items) == 2
    for prompt_ids, comp_ids in items:
        assert prompt_ids and comp_ids


def test_chat_anchor_token_loss_modes():
    pol = torch.log(torch.tensor([0.5, 0.25]))
    ref = torch.log(torch.tensor([0.5, 0.5]))
    sft = train_grpo.chat_anchor_token_loss(pol, None, "sft")
    assert torch.allclose(sft, -pol.float())
    kl = train_grpo.chat_anchor_token_loss(pol, ref, "kl")
    assert bool((kl >= 0).all())  # k3 KL estimator is non-negative
    assert float(kl[0]) == pytest.approx(0.0, abs=1e-6)  # identical dists -> 0
    with pytest.raises(ValueError, match="kl"):
        train_grpo.chat_anchor_token_loss(pol, None, "kl")
    with pytest.raises(ValueError, match="Unknown"):
        train_grpo.chat_anchor_token_loss(pol, ref, "bogus")


def test_chat_anchor_sample_batch():
    items = [([1], [2]), ([3], [4])]
    import random

    rng = random.Random(0)
    assert train_grpo.sample_chat_anchor_batch(items, 0, rng) == []
    assert len(train_grpo.sample_chat_anchor_batch(items, 5, rng)) == 5  # with replacement
    assert len(train_grpo.sample_chat_anchor_batch(items, 2, rng)) == 2


# ---------------------------------------------------------------------------
# eval_reasoning: unclosed-think salvage + quote echo
# ---------------------------------------------------------------------------


def test_strip_thinking_salvage_unclosed():
    text = "<think>reasoning...\n#### 42"
    assert eval_reasoning.strip_thinking(text) == ""  # strict legacy
    assert eval_reasoning.strip_thinking(text, salvage_unclosed=True) == "reasoning...\n#### 42"


def test_extract_numeric_answer_salvages_explicit_marker_only():
    # unclosed think WITH an explicit #### marker -> salvaged.
    assert eval_reasoning.extract_numeric_answer("<think>blah\n#### 42") == "42"
    # unclosed think with ONLY a bare trailing number (no explicit marker) -> None.
    assert eval_reasoning.extract_numeric_answer("<think>blah 42") is None
    # clean closed think still extracts normally.
    assert eval_reasoning.extract_numeric_answer("<think>b</think>\n#### 7") == "7"


def test_extract_numeric_answer_strips_quote_echo():
    assert eval_reasoning.extract_numeric_answer("#### '42'.") == "42"
    assert eval_reasoning.extract_numeric_answer("#### \"42\"") == "42"
    assert eval_reasoning.extract_numeric_answer("#### `42`") == "42"


def test_think_block_counts():
    assert eval_reasoning.think_block_counts("no think") == (0, 0)
    assert eval_reasoning.think_block_counts("<think>a</think>") == (1, 0)
    assert eval_reasoning.think_block_counts("<think>a") == (1, 1)


# ---------------------------------------------------------------------------
# eval_mc: quad-projection guard + offline ensemble
# ---------------------------------------------------------------------------


class _QuadProjModel:
    use_quad_rbf_head = True

    def _project_logits_from_emb(self, h, q_emb=None):
        return h


class _NoQuadProjModel:
    use_quad_rbf_head = True

    def _project_logits_from_emb(self, h):  # no q_emb param
        return h


class _PlainModel:
    use_quad_rbf_head = False


def test_supports_quad_projection_guard():
    assert eval_mc._supports_quad_projection(_QuadProjModel()) is True
    assert eval_mc._supports_quad_projection(_NoQuadProjModel()) is False
    assert eval_mc._supports_quad_projection(_PlainModel()) is False  # no proj at all
    assert eval_mc._supports_quad_projection(object()) is False


def _write_preds(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_ensemble_preds_files_prob_average(tmp_path: Path):
    # two runs that disagree; prob-average should blend toward agreement.
    def rows(favor_gold: bool):
        out = []
        for task in ("arc_easy", "piqa"):
            for idx in range(4):
                gold = idx % 2
                lls = ([3.0, 1.0] if gold == 0 else [1.0, 3.0]) if favor_gold else ([1.0, 3.0] if gold == 0 else [3.0, 1.0])
                out.append({"task": task, "idx": idx, "gold": gold,
                            "loglikelihoods": lls, "loglikelihoods_norm": lls})
        return out

    pa = tmp_path / "a.jsonl"
    pb = tmp_path / "b.jsonl"
    _write_preds(pa, rows(True))
    _write_preds(pb, rows(False))
    res = eval_mc.ensemble_preds_files([str(pa), str(pb)], mode="prob")
    assert res["n_runs"] == 2 and res["n_items"] == 8
    assert 0.0 <= res["macro_acc"] <= 1.0
    assert set(res["per_task"].keys()) == {"arc_easy", "piqa"}
    # identical runs -> ensemble matches the (fully correct) run.
    res_same = eval_mc.ensemble_preds_files([str(pa), str(pa)], mode="prob")
    assert res_same["macro_acc"] == pytest.approx(1.0)


def test_ensemble_preds_files_guards(tmp_path: Path):
    pa = tmp_path / "a.jsonl"
    _write_preds(pa, [{"task": "t", "idx": 0, "gold": 0,
                       "loglikelihoods": [1.0, 2.0], "loglikelihoods_norm": [1.0, 2.0]}])
    with pytest.raises(ValueError, match="at least 2"):
        eval_mc.ensemble_preds_files([str(pa)])
    # item-set mismatch
    pb = tmp_path / "b.jsonl"
    _write_preds(pb, [{"task": "t", "idx": 99, "gold": 0,
                       "loglikelihoods": [1.0, 2.0], "loglikelihoods_norm": [1.0, 2.0]}])
    with pytest.raises(ValueError, match="item-set mismatch"):
        eval_mc.ensemble_preds_files([str(pa), str(pb)])


def test_ensemble_preds_cli_flag():
    args = eval_mc.parse_args(["--ensemble-preds", "a.jsonl", "b.jsonl"])
    assert args.ensemble_preds == ["a.jsonl", "b.jsonl"]


# ---------------------------------------------------------------------------
# eval_chat_smoke: --gate
# ---------------------------------------------------------------------------


def _smoke_summary(turns_by_cat: dict[str, list[dict]]) -> dict:
    results = []
    for cat, turns in turns_by_cat.items():
        results.append({"id": f"id_{cat}", "category": cat, "turns": turns})
    return {"results": results}


def _turn(text: str, *, empty: bool = False, slop: bool = False) -> dict:
    return {"assistant": text, "is_empty": empty, "is_slop": slop}


def test_chat_gate_passes_clean():
    s = _smoke_summary({
        "casual": [_turn("hey! good, you?")],
        "math_logic": [_turn("<think>17*6=102</think> #### 102")],  # think ok on math
    })
    gate = eval_chat_smoke.evaluate_chat_gate(s)
    assert gate["passed"] is True


def test_chat_gate_fails_on_format_leak_general():
    s = _smoke_summary({"casual": [_turn("<think>hi</think> #### hello")]})
    gate = eval_chat_smoke.evaluate_chat_gate(s)
    assert gate["passed"] is False and gate["n_format_leak"] == 1


def test_chat_gate_fails_on_empty_slop_repetition():
    s = _smoke_summary({
        "casual": [_turn("", empty=True)],
        "explanation": [_turn("As an AI language model, I cannot help.", slop=True)],
        "instruction": [_turn("the the the the the the the the the the the the the the the the the")],
    })
    gate = eval_chat_smoke.evaluate_chat_gate(s)
    assert gate["passed"] is False
    assert gate["n_empty"] == 1 and gate["n_slop"] >= 1 and gate["n_rep_loop"] >= 1


def test_chat_gate_flag_present():
    args = eval_chat_smoke.parse_args(["--checkpoint", "x.pt", "--gate"])
    assert args.gate is True


# ---------------------------------------------------------------------------
# chat: decoding defaults + web POST
# ---------------------------------------------------------------------------


def test_generation_config_neutral_defaults():
    # library-neutral dataclass defaults keep exact greedy/parity semantics.
    cfg = chat.GenerationConfig()
    assert cfg.min_p == 0.0 and cfg.dry_multiplier == 0.0


def test_repl_state_antirep_defaults_on():
    st = chat.ReplState()
    assert st.min_p == 0.05 and st.rep_penalty == 1.2 and st.dry_multiplier == 0.8
    assert st.think_loop_breaker is True


def test_sample_next_token_batch_greedy_parity():
    logits = torch.tensor([[0.1, 2.0, 0.3], [5.0, 0.1, 0.2]])
    batch = chat.sample_next_token_batch(logits, temperature=0.0)
    assert batch == [1, 0]  # per-row argmax
    single0 = chat.sample_next_token(logits[0], temperature=0.0)
    single1 = chat.sample_next_token(logits[1], temperature=0.0)
    assert batch == [single0, single1]


def test_web_post_respects_antirep_defaults(tmp_path: Path):
    ckpt = tmp_path / "ckpt.pt"
    cfg = _save_tiny_ckpt(ckpt)
    m, cfg2, info = chat.load_checkpoint(ckpt, device_arg="cpu", dtype_arg="fp32")
    tok = DummyTokenizer()
    defaults = chat.ReplState(loops=2, max_loops=cfg2.max_loops, temperature=0.0, max_new_tokens=4)
    server = chat.ChatWebServer(("127.0.0.1", 0), m, tok, cfg2, info, defaults)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}],
                             "max_new_tokens": 4, "temperature": 0.0, "loops": 2}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            raw = resp.read().decode()
        assert "data: " in raw and '"done"' in raw
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# merge_wise_ft: PLE-gate decoupling
# ---------------------------------------------------------------------------


def test_is_engram_ple_gate_key_precision():
    assert merge_wise_ft.is_engram_ple_gate_key("engram_core_gate.gate_proj.weight")
    assert merge_wise_ft.is_engram_ple_gate_key("engram_post_prelude.gate_proj.bias")
    assert not merge_wise_ft.is_engram_ple_gate_key("engram_table.weight")
    assert not merge_wise_ft.is_engram_ple_gate_key("engram_core_gate.out_proj.weight")
    assert not merge_wise_ft.is_engram_ple_gate_key("attn.gate_proj.weight")


def _save_merge_ckpt(path: Path, val: float) -> None:
    sd = {
        "model.linear.weight": torch.full((2, 2), val),
        "engram_table.weight": torch.full((3, 2), val),
        "engram_core_gate.gate_proj.weight": torch.full((2, 2), val),
        "engram_core_gate.gate_proj.bias": torch.full((2,), val),
        "engram_core_gate.out_proj.weight": torch.full((2, 2), val),
    }
    torch.save({"model_state_dict": sd, "config": {}}, path)


def test_merge_wise_ft_ple_alpha_decouples_gate(tmp_path: Path):
    base = tmp_path / "base.pt"
    ft = tmp_path / "ft.pt"
    out = tmp_path / "out.pt"
    _save_merge_ckpt(base, 0.0)
    _save_merge_ckpt(ft, 1.0)
    res = merge_wise_ft.merge_checkpoints(
        [base, ft], out, alpha=0.5, engram_alpha=1.0, engram_ple_alpha=0.0,
        min_engram_retention=0.0,
    )
    sd = torch.load(out, weights_only=False)["model_state_dict"]
    assert sd["model.linear.weight"][0, 0].item() == pytest.approx(0.5)  # global alpha
    assert sd["engram_table.weight"][0, 0].item() == pytest.approx(1.0)  # engram_alpha
    assert sd["engram_core_gate.gate_proj.weight"][0, 0].item() == pytest.approx(0.0)  # ple_alpha
    assert sd["engram_core_gate.gate_proj.bias"][0].item() == pytest.approx(0.0)  # ple_alpha
    # out_proj is NOT a gate param -> follows engram_alpha.
    assert sd["engram_core_gate.out_proj.weight"][0, 0].item() == pytest.approx(1.0)
    assert res["merge_meta"]["engram_ple_alpha"] == pytest.approx(0.0)


def test_merge_wise_ft_ple_alpha_backwards_compat(tmp_path: Path):
    base = tmp_path / "base.pt"
    ft = tmp_path / "ft.pt"
    out = tmp_path / "out.pt"
    _save_merge_ckpt(base, 0.0)
    _save_merge_ckpt(ft, 1.0)
    # no ple_alpha -> PLE gate follows engram_alpha (legacy behavior).
    res = merge_wise_ft.merge_checkpoints(
        [base, ft], out, alpha=0.5, engram_alpha=1.0, min_engram_retention=0.0,
    )
    sd = torch.load(out, weights_only=False)["model_state_dict"]
    assert sd["engram_core_gate.gate_proj.weight"][0, 0].item() == pytest.approx(1.0)
    assert res["merge_meta"]["engram_ple_alpha"] is None


def test_merge_wise_ft_ple_alpha_mutually_exclusive_with_keep(tmp_path: Path):
    base = tmp_path / "base.pt"
    ft = tmp_path / "ft.pt"
    _save_merge_ckpt(base, 0.0)
    _save_merge_ckpt(ft, 1.0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        merge_wise_ft.merge_checkpoints(
            [base, ft], tmp_path / "o.pt", alpha=0.5,
            engram_ple_alpha=0.5, keep_engram_from="ft", min_engram_retention=0.0,
        )


# ---------------------------------------------------------------------------
# generate_rft_rollouts: stratification + think_mode
# ---------------------------------------------------------------------------


def _mk_prompts(n_hard: int, n_synth: int):
    prompts = [
        rft.RFTPrompt(question=f"hard {i}", answer=str(i), source="metamath")
        for i in range(n_hard)
    ]
    prompts += [
        rft.RFTPrompt(question=f"synth {i}", answer=str(i), source="synthetic_gsm8k")
        for i in range(n_synth)
    ]
    return prompts


def test_stratified_truncate_reserves_synthetic():
    import random

    prompts = _mk_prompts(100, 20)
    random.Random(42).shuffle(prompts)
    # legacy cut drowns synthetic.
    leg = rft._stratified_truncate(prompts, 10, 0.0, random.Random(42))
    n_leg = sum(1 for p in leg if p.source.startswith("synthetic_"))
    # stratified cut reserves the requested fraction.
    strat = rft._stratified_truncate(prompts, 10, 0.5, random.Random(42))
    n_strat = sum(1 for p in strat if p.source.startswith("synthetic_"))
    assert len(strat) == 10 and n_strat >= 5
    assert n_strat >= n_leg  # reservation never reduces synthetic representation
    # frac=1.0 reserves all slots for synthetic (when available).
    all_s = rft._stratified_truncate(prompts, 10, 1.0, random.Random(42))
    assert sum(1 for p in all_s if p.source.startswith("synthetic_")) == 10
    # determinism.
    a = rft._stratified_truncate(prompts, 10, 0.5, random.Random(42))
    b = rft._stratified_truncate(prompts, 10, 0.5, random.Random(42))
    assert [p.question for p in a] == [p.question for p in b]


def test_load_prompts_min_synthetic_frac(tmp_path: Path):
    f = tmp_path / "hard.jsonl"
    f.write_text(
        "\n".join(json.dumps({"prompt": f"hard {i}?", "answer": str(i), "source": "metamath"})
                  for i in range(50)),
        encoding="utf-8",
    )
    # no synthetic -> frac has no effect, cap still applies.
    capped = rft.load_prompts([str(f)], seed=0, max_prompts=5, min_synthetic_frac=0.5, verbose=False)
    assert len(capped) == 5


def test_rft_trajectory_filter_think_modes():
    plain = "2 + 2 = 4.\n#### 4"
    stray_close = "#### 4</think>"
    unclosed = "<think>2+2=4\n#### 4"
    closed = "<think>2+2=4</think>\n#### 4"
    # none: plain + stray close accepted; unclosed open still rejected.
    assert rft.trajectory_filter(plain, max_tokens=512, think_mode="none")[0] is True
    assert rft.trajectory_filter(stray_close, max_tokens=512, think_mode="none")[0] is True
    assert rft.trajectory_filter(unclosed, max_tokens=512, think_mode="none") == (False, "malformed_think")
    # optional (legacy): strict balance rejects stray close + unclosed.
    assert rft.trajectory_filter(stray_close, max_tokens=512, think_mode="optional")[0] is False
    assert rft.trajectory_filter(plain, max_tokens=512, think_mode="optional")[0] is True
    # required: needs a valid closed think block.
    assert rft.trajectory_filter(plain, max_tokens=512, think_mode="required") == (False, "missing_think")
    assert rft.trajectory_filter(closed, max_tokens=512, think_mode="required")[0] is True


def test_rft_think_mode_cli_and_yield_flags():
    args = rft.parse_args([
        "--ckpt", "x.pt", "--out-dir", "/tmp/o",
        "--think-mode", "none", "--synthetic-min-frac", "0.3", "--max-kept-rows", "500",
    ])
    assert args.think_mode == "none"
    assert args.synthetic_min_frac == pytest.approx(0.3)
    assert args.max_kept_rows == 500
    # defaults preserve legacy behavior.
    d = rft.parse_args(["--ckpt", "x.pt", "--out-dir", "/tmp/o"])
    assert d.think_mode == "optional" and d.synthetic_min_frac == 0.0 and d.max_kept_rows == 0


# ---------------------------------------------------------------------------
# scripts/run_stage34_v3.sh: bash syntax + flag smoke
# ---------------------------------------------------------------------------


def test_run_stage34_v3_bash_syntax():
    script = REPO_ROOT / "scripts" / "run_stage34_v3.sh"
    assert script.is_file()
    proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_run_stage34_v3_dry_run_flags():
    script = REPO_ROOT / "scripts" / "run_stage34_v3.sh"
    proc = subprocess.run(
        ["bash", str(script), "--stage2-ckpt", "/tmp/f.pt", "--data-dir", "/tmp/d",
         "--work-root", "/tmp/w", "--dry-run"],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    # stage ordering + key required flags present in the emitted commands.
    assert "train_sft.py" in out and "train_grpo.py" in out
    assert "eval_chat_smoke.py" in out and "--gate" in out
    assert "--think-mode none" in out
    assert "--chat-anchor-weight 0.25" in out
    assert "--ratio-mode cispo" in out
    # safe CISPO: must NOT pass --cispo-clip-low 0.0
    assert "--cispo-clip-low 0.0" not in out
    assert "merge_wise_ft.py" in out


# ---------------------------------------------------------------------------
# chat anchor: gradient smoke on a tiny model
# ---------------------------------------------------------------------------


def test_chat_anchor_accumulate_grads_smoke():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    model.train()
    tok = DummyTokenizer()
    rows = [{"prompt": "hi", "completion": "hello"}]
    items = train_grpo.tokenize_chat_anchor_rows(rows, tok, max_prompt_len=32)
    assert items, "anchor rows must tokenize"
    ref_model = build_model(cfg, load_canon_from_tokenizer=False)
    ref_model.eval()
    mean_loss, mean_kl = train_grpo.accumulate_chat_anchor_grads(
        model, ref_model, items, mode="kl", weight=0.25, device=torch.device("cpu"),
    )
    assert math.isfinite(mean_loss) and math.isfinite(mean_kl)
    # at least one parameter received a finite gradient.
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "chat-anchor backward must populate gradients"
    assert all(bool(torch.isfinite(g).all()) for g in grads)


# ---------------------------------------------------------------------------
# train_grpo <-> model.py left-padded batched rollout integration
# ---------------------------------------------------------------------------


def test_grpo_batched_rollout_left_pad_matches_solo_greedy():
    """generate_rollouts_batch must detect model.py's attention_mask (inspect-verified)
    and left-pad mixed-length prompts; greedy completions must match solo exact-length
    decode token-for-token (mask threaded through prefill + every cached decode step)."""
    import inspect as _inspect

    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    model.eval()

    class _PadTok(DummyTokenizer):
        vocab_size = 64
        pad_token_id = 0

    tok = _PadTok()
    # post-merge contract: the real model.py forward accepts attention_mask
    assert "attention_mask" in _inspect.signature(model.forward).parameters

    prompts = [
        [5, 6, 7, 8],
        [9, 10],
        [11, 12, 13],
    ]
    common = dict(
        max_new_tokens=6,
        max_seq_len=64,
        temperature=0.0,  # greedy argmax: deterministic parity check
        top_p=1.0,
        device=torch.device("cpu"),
    )
    batched = train_grpo.generate_rollouts_batch(
        model, tok, prompts, allow_left_pad=True, **common
    )
    assert len(batched) == len(prompts)
    for comp in batched:
        assert 1 <= len(comp) <= 6

    solos = [
        train_grpo.generate_rollouts_batch(model, tok, [p], allow_left_pad=False, **common)[0]
        for p in prompts
    ]
    assert batched == solos, "left-padded batched greedy decode diverged from solo decode"

    # guard intact: mixed lengths without allow_left_pad must still raise
    with pytest.raises(ValueError, match="exact token length"):
        train_grpo.generate_rollouts_batch(
            model, tok, prompts[:2], allow_left_pad=False, **common
        )
