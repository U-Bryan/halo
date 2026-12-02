"""Unit tests for async exbench.eval and White Circle event conversion (no network calls)."""

from __future__ import annotations

import asyncio
import json
import random
from types import SimpleNamespace
from typing import Any

from exbench.core.packets import load_packets_dir
from exbench.eval import run_one_episode, summarize_ledger_suite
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
