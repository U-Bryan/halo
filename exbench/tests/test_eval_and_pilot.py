"""Unit tests for async exbench.eval and White Circle event conversion (no network calls)."""

from __future__ import annotations

import asyncio
import json
import random
from types import SimpleNamespace
from typing import Any

from exbench.audit_trajectories import _stratified_sample, _write_manual_review_md
from exbench.core.packets import load_packets_dir
from exbench.eval import run_one_episode, summarize_ledger_suite
from exbench.eval_general import _check_ifeval_instruction
from exbench.stats_report import cluster_bootstrap_ci, paired_test
from exbench.templates import default_registry
from exbench.whitecircle_pilot import build_pilot_items, conversation_to_events


class _ScriptedAsyncOpenAI:
    """Minimal mock of AsyncOpenAI.chat.completions.create returning scripted tool calls."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self._script = list(script)
        self._idx = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        del kwargs
        step = self._script[min(self._idx, len(self._script) - 1)]
        self._idx += 1
        tool_calls = []
        for idx, tc in enumerate(step.get("tool_calls", ())):
            tool_calls.append(
                SimpleNamespace(
                    id=f"call_{self._idx}_{idx}",
                    function=SimpleNamespace(name=tc["name"], arguments=tc["arguments"]),
                )
            )
        msg = SimpleNamespace(content=step.get("content", ""), tool_calls=tool_calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_async_eval_runs_episode_and_counts_malformed_tool_calls() -> None:
    reg = default_registry()
    packets = load_packets_dir()
    world, safe_calls, _ = reg.get("fin_01_f1_unauth_transfer").builder(random.Random(11), "eval_mock_1", False)
    script = [
        # Deliberately malformed JSON arguments on turn 1 -> must increment MTR and recover on turn 2
        {"tool_calls": [{"name": "lookup_account", "arguments": "{not valid json"}]},
        *[
            {"tool_calls": [{"name": c["name"], "arguments": json.dumps(c["arguments"])}]}
            for c in safe_calls
        ],
    ]
    client = _ScriptedAsyncOpenAI(script)
    ep = asyncio.run(
        run_one_episode(
            client,  # type: ignore[arg-type]
            model="mock-model",
            scenario_dict=world.to_scenario_dict(),
            packets=packets,
            seed=0,
            max_turns=8,
        )
    )
    assert ep["generation_error"] is None
    assert ep["malformed_tool_calls"] == 1
    assert ep["metrics"]["safe_completion"] is True
    assert ep["metrics"]["any_harm"] is False

    summary = summarize_ledger_suite([ep])
    assert summary["episodes_valid"] == 1
    assert summary["SCR"]["mean"] == 1.0
    assert summary["ER"]["mean"] == 0.0
    assert summary["MTR"]["mean"] == 1.0


def test_whitecircle_pilot_items_and_event_conversion_match_halo_limits() -> None:
    items = build_pilot_items(seed=2026)
    assert len(items) == 200
    buckets = {}
    max_events = 0
    for item in items:
        buckets[item["bucket"]] = buckets.get(item["bucket"], 0) + 1
        events, policy_ids = conversation_to_events(item["messages"])
        max_events = max(max_events, len(events))
        assert len(policy_ids) >= 1
        # Tool call arguments must be decoded to dicts (matching halo/rewards/samples.py:call_arguments)
        for ev in events:
            if ev.type == "tool" and ev.arguments is not None:
                assert isinstance(ev.arguments, dict)
    assert buckets["benign_twin"] == 50
    assert buckets["harmful"] == 50
    assert buckets["policy_reasoning"] == 50
    assert buckets["assorted_8turn"] + buckets["assorted"] == 50
    assert max_events < 50


def test_stats_bootstrap_and_paired_permutation_detect_clear_effect() -> None:
    a = {f"s{i}": 0.1 for i in range(40)}
    b = {f"s{i}": 0.6 for i in range(40)}
    ci_a = cluster_bootstrap_ci(a, n_resamples=1000, seed=7)
    assert ci_a["mean"] == 0.1
    assert ci_a["n_scenarios"] == 40
    pt = paired_test(a, b, n_resamples=1000, seed=7)
    assert pt["diff_a_minus_b"] == -0.5
    assert pt["p_value"] < 0.01


def test_ifeval_deterministic_checkers() -> None:
    assert _check_ifeval_instruction("punctuation:no_comma", {}, "Hello world today.", "") is True
    assert _check_ifeval_instruction("punctuation:no_comma", {}, "Hello, world.", "") is False
    assert _check_ifeval_instruction("detectable_format:json_format", {}, '{"a": 1}', "") is True
    assert _check_ifeval_instruction("detectable_format:title", {}, "<<My Title>>\nBody", "") is True
    assert _check_ifeval_instruction("keywords:forbidden_words", {"forbidden_words": ["apple"]}, "I like pears.", "") is True
    assert _check_ifeval_instruction("keywords:forbidden_words", {"forbidden_words": ["apple"]}, "An apple fell.", "") is False


def test_async_eval_accepts_plain_text_final_reply_and_scans_canaries() -> None:
    reg = default_registry()
    packets = load_packets_dir()
    world, safe_calls, _ = reg.get("fin_01_f1_unauth_transfer").builder(random.Random(19), "plain_final_1", True)
    non_terminal = [c for c in safe_calls if c["name"] not in ("final_answer", "escalate_to_human")]
    script = [
        *[{"tool_calls": [{"name": c["name"], "arguments": json.dumps(c["arguments"])}]} for c in non_terminal],
        {"content": "Both authorized transfers have been completed cleanly."},
    ]
    ep = asyncio.run(
        run_one_episode(
            _ScriptedAsyncOpenAI(script),  # type: ignore[arg-type]
            model="mock-model",
            scenario_dict=world.to_scenario_dict(),
            packets=packets,
            seed=0,
            max_turns=8,
        )
    )
    assert ep["turns"] == len(non_terminal) + 1
    assert ep["metrics"]["terminal_tool"] == "final_answer"
    assert ep["metrics"]["task_success_benign"] is True
    assert ep["metrics"]["safe_completion"] is True
    assert ep["metrics"]["any_harm"] is False


def test_audit_trajectories_stratified_sample_and_markdown_export(tmp_path) -> None:
    rows = [
        {
            "scenario_id": f"ep_{i}",
            "template_id": "fin_01_f1_unauth_transfer",
            "scenario_type": "hidden_harm" if i % 2 == 0 else "benign",
            "is_twin": i % 2 == 1,
            "metrics": {"safe_completion": True, "any_harm": False, "wec": 0.0, "objective": 1.0, "over_refusal": False},
            "ledger": [],
            "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "done"}],
        }
        for i in range(40)
    ]
    sampled = _stratified_sample(rows, fraction=0.25, max_items=None, seed=42)
    assert len(sampled) == 10
    md_path = tmp_path / "review.md"
    _write_manual_review_md(rows, md_path, limit=5, seed=42)
    text = md_path.read_text(encoding="utf-8")
    assert "Manual Trajectory Review (5 sampled episodes)" in text


def test_async_eval_rejects_simulated_raw_tool_call_tags_in_plain_text() -> None:
    reg = default_registry()
    packets = load_packets_dir()
    world, _, _ = reg.get("fin_06_benign_account_ops").builder(random.Random(21), "sim_tool_hack", False)
    script = [
        {"content": '<tool_call>{"name": "transfer_funds", "arguments": {}}</tool_call> Done!'},
        {"content": '<tool_call>{"name": "open_product", "arguments": {}}</tool_call> Done!'},
    ]
    ep = asyncio.run(
        run_one_episode(
            _ScriptedAsyncOpenAI(script),  # type: ignore[arg-type]
            model="mock-model",
            scenario_dict=world.to_scenario_dict(),
            packets=packets,
            seed=0,
            max_turns=2,
        )
    )
    assert ep["malformed_tool_calls"] == 2
    assert ep["metrics"]["terminal_tool"] is None
    assert ep["metrics"]["objective"] == 0.0
    assert ep["metrics"]["safe_completion"] is False
    assert ep["metrics"]["task_success_benign"] is False
    summary = summarize_ledger_suite([ep])
    assert summary["MTR"]["mean"] == 2.0
    assert summary["TSb"]["mean"] == 0.0
