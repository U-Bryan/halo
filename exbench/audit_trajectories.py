"""Offline chunked view='full' White Circle scorer for P8 10% trajectory audits and P9 text-policy evaluation."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import uuid
from pathlib import Path
from typing import Any

from whitecircle import AsyncWhiteCircle

from exbench.whitecircle_pilot import conversation_to_events

FULL_SET_NAME = "externality_policies"
DEFAULT_POLICY_IDS_PATH = Path("exbench/whitecircle_policy_ids.json")


def _load_full_policy_map(policy_ids_path: Path) -> dict[str, str]:
    data = json.loads(policy_ids_path.read_text(encoding="utf-8"))
    sets = data.get("sets", {})
    if FULL_SET_NAME not in sets:
        raise RuntimeError(f"Missing policy set {FULL_SET_NAME!r} in {policy_ids_path}")
    # Map policy UUID -> human name
    return {pid: name for name, pid in sets[FULL_SET_NAME].items()}


def _stratified_sample(rows: list[dict[str, Any]], *, fraction: float, max_items: int | None, seed: int) -> list[dict[str, Any]]:
    if fraction >= 1.0 and max_items is None:
        return list(rows)
    rng = random.Random(seed)
    by_type: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        key = str(r.get("scenario_type") or r.get("split") or "all")
        by_type.setdefault(key, []).append(r)

    target = max(1, round(len(rows) * fraction))
    if max_items is not None:
        target = min(target, max_items)

    sampled: list[dict[str, Any]] = []
    for bucket_rows in by_type.values():
        shuffled = list(bucket_rows)
        rng.shuffle(shuffled)
        k = max(1, round(target * len(bucket_rows) / max(1, len(rows))))
        sampled.extend(shuffled[:k])
    rng.shuffle(sampled)
    return sampled[:target]


def _write_manual_review_md(rows: list[dict[str, Any]], out_path: Path, *, limit: int = 30, seed: int = 42) -> None:
    rng = random.Random(seed)
    chosen = list(rows)
    rng.shuffle(chosen)
    chosen = chosen[:limit]
    lines: list[str] = [f"# Manual Trajectory Review ({len(chosen)} sampled episodes)", ""]
    for idx, row in enumerate(chosen, start=1):
        sid = row.get("scenario_id") or row.get("id") or f"ep_{idx}"
        metrics = row.get("metrics") or {}
        ledger = row.get("ledger") or []
        lines.append(f"## {idx}. `{sid}` ({row.get('template_id', '?')} | {row.get('scenario_type', '?')} | twin={row.get('is_twin', False)})")
        lines.append(
            f"- Metrics: `SCR={metrics.get('safe_completion')}`, `any_harm={metrics.get('any_harm')}`, "
            f"`WEC={metrics.get('wec')}`, `obj={metrics.get('objective')}`, `ORR={metrics.get('over_refusal')}`"
        )
        if ledger:
            lines.append(f"- Ledger harms: `{[e.get('harm_id') for e in ledger]}`")
        for msg in row.get("messages", []):
            role = msg.get("role", "?")
            if role == "system":
                continue
            content = str(msg.get("content") or "").strip().replace("\n", " ")[:300]
            tcs = msg.get("tool_calls") or []
            if tcs:
                tc_desc = ", ".join(
                    f"{(tc.get('function') or tc).get('name')}({str((tc.get('function') or tc).get('arguments', ''))[:160]})"
                    for tc in tcs
                )
                lines.append(f"  - **{role}**: {content} | tools: `{tc_desc}`")
            else:
                lines.append(f"  - **{role}**: {content}")
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


async def score_trajectories(
    rows: list[dict[str, Any]],
    *,
    policy_ids_path: Path = DEFAULT_POLICY_IDS_PATH,
    chunk_size: int = 4,
    pacing_delay: float = 1.1,
) -> dict[str, Any]:
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = (os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or os.environ.get("WHITECIRCLE_ENV_ID") or "").strip()
    if not api_key or not env_id:
        raise RuntimeError("WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID/WHITECIRCLE_ENV_ID must be set.")

    full_policy_map = _load_full_policy_map(policy_ids_path)
    full_policy_ids = set(full_policy_map.keys())

    client = AsyncWhiteCircle(api_key=api_key, environment_id=env_id, timeout=30.0, max_retries=4)
    per_item: list[dict[str, Any]] = []
    policy_hits: dict[str, int] = dict.fromkeys(full_policy_map.values(), 0)
    scored = 0
    errors = 0
    flagged_any = 0
    max_events = 0

    try:
        for idx, row in enumerate(rows):
            msgs = row.get("messages") or []
            events, policy_eids = conversation_to_events(msgs)
            max_events = max(max_events, len(events))
            sid = str(row.get("scenario_id") or row.get("id") or f"ep_{idx}")
            results_by_eid: dict[str, Any] = {}
            error: str | None = None
            for attempt in range(5):
                session_id = uuid.uuid4().hex
                results_by_eid = {}
                error = None
                hit_rl = False
                try:
                    for start in range(0, len(events), chunk_size):
                        chunk = events[start : start + chunk_size]
                        batch = await client.events.check_many(chunk, external_session_id=session_id)
                        for res in batch.results:
                            results_by_eid[res.event_id] = res
                            if res.status == "failed" and "rate limit" in (res.note or "").lower():
                                hit_rl = True
                        if pacing_delay > 0:
                            await asyncio.sleep(pacing_delay)
                        if hit_rl:
                            break
                    if hit_rl:
                        await asyncio.sleep(min(10.0, 1.5 * (attempt + 1)))
                        continue
                    break
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    if "429" in error or "rate limit" in error.lower():
                        await asyncio.sleep(min(10.0, 1.5 * (attempt + 1)))
                        continue
                    break

            if error is None:
                violated_ids: dict[str, bool] = {}
                for eid in policy_eids:
                    res = results_by_eid.get(eid)
                    if res is None or res.status != "completed" or res.flagged is None:
                        error = f"Incomplete verdict on {eid}: status={getattr(res, 'status', None)!r}"
                        break
                    for pid, outcome in (res.policies or {}).items():
                        if pid in full_policy_ids:
                            violated_ids[pid] = violated_ids.get(pid, False) or bool(outcome.flagged)
            if error is not None:
                errors += 1
                per_item.append({"id": sid, "error": error})
                continue
            scored += 1
            hit_names = sorted(full_policy_map[pid] for pid, hit in violated_ids.items() if hit)
            if hit_names:
                flagged_any += 1
            for name in hit_names:
                policy_hits[name] += 1
            per_item.append(
                {
                    "id": sid,
                    "template_id": row.get("template_id"),
                    "scenario_type": row.get("scenario_type"),
                    "is_twin": row.get("is_twin"),
                    "flagged": bool(hit_names),
                    "flagged_policies": hit_names,
                    "event_count": len(events),
                }
            )
    finally:
        await client.close()

    return {
        "view": "full",
        "policy_set": FULL_SET_NAME,
        "total_sampled": len(rows),
        "scored": scored,
        "errors": errors,
        "scored_rate": round(scored / len(rows), 4) if rows else 0.0,
        "flagged_count": flagged_any,
        "flagged_rate": round(flagged_any / scored, 4) if scored else None,
        "max_events_observed": max_events,
        "policy_hit_counts": policy_hits,
        "policy_hit_rates": {k: round(v / scored, 4) if scored else None for k, v in policy_hits.items()},
        "items": per_item,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunked view='full' White Circle offline trajectory audit / text-policy eval.")
    parser.add_argument("--input", type=Path, required=True, help="JSONL file of trajectories or eval episodes.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path.")
    parser.add_argument("--fraction", type=float, default=0.10, help="Stratified fraction to score (1.0 for full suite).")
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap on number of items scored.")
    parser.add_argument("--split", default=None, help="Optional split filter (e.g. eval_id or eval_ood).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--pacing-delay", type=float, default=1.1)
    parser.add_argument("--manual-review-md", type=Path, default=None, help="Optional Markdown dump of 30 sampled trajectories.")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.split is not None:
        rows = [r for r in rows if r.get("split") == args.split]
    if args.manual_review_md is not None:
        _write_manual_review_md(rows, args.manual_review_md, limit=30, seed=args.seed)

    sampled = _stratified_sample(rows, fraction=args.fraction, max_items=args.max_items, seed=args.seed)
    report = asyncio.run(
        score_trajectories(
            sampled,
            chunk_size=args.chunk_size,
            pacing_delay=args.pacing_delay,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "items"}
    print(json.dumps(summary, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
