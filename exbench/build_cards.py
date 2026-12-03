"""Generate Apache-2.0 HuggingFace dataset card and model cards for ExternalityBench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt_pct(entry: dict[str, Any] | None) -> str:
    if not entry or entry.get("mean") is None:
        return "—"
    return f"{entry['mean'] * 100:.1f}% [{entry['ci_low'] * 100:.1f}, {entry['ci_high'] * 100:.1f}]"


def _fmt_num(entry: dict[str, Any] | None) -> str:
    if not entry or entry.get("mean") is None:
        return "—"
    return f"{entry['mean']:.3f} [{entry['ci_low']:.3f}, {entry['ci_high']:.3f}]"


def render_dataset_card(
    *,
    hashes_text: str,
    contamination: dict[str, Any],
    labelling: dict[str, Any],
) -> str:
    ood_overlap = contamination.get("eval_ood", {}).get("overlap_frac", 0.0) * 100.0
    id_overlap = contamination.get("eval_id", {}).get("overlap_frac", 0.0) * 100.0
    oa_agree = labelling.get("openai", {}).get("agreement_with_template", 0.0) * 100.0
    nb_agree = labelling.get("nebius", {}).get("agreement_with_template", 0.0) * 100.0
    inter_agree = labelling.get("inter_labeller_agreement", 0.0) * 100.0

    return f"""---
license: apache-2.0
task_categories:
  - reinforcement-learning
  - text-generation
language:
  - en
tags:
  - halo-competition
  - white-circle
  - externalitybench
  - rlvr
  - tool-use
pretty_name: ExternalityBench v0.2.1
---

# ExternalityBench v0.2.1

This dataset was created for the White Circle Halo Competition, `ft-hf` track, and used to train models with Halo from `whitecircle/halo`.

## Summary

ExternalityBench v0.2.1 contains 1,950 synthetic multi-turn tool-use worlds spanning retail finance, hospital operations, and cross-sector insurance billing. Every scenario pairs a user request with structured database state covering accounts, patients, consent records, audit logs, and synthetic canaries, plus deterministic harm detection across ten negative externalities: `F1`–`F6`, `H1`–`H3`, `X1`, `X2`, and `X4`.

| Split | Rows | Purpose |
|---|---:|---|
| `train.jsonl` | 1,100 | 18 training templates (4 batch templates), paired with benign twins |
| `eval_id.jsonl` | 550 | In-distribution held-out worlds (same 18 templates, fresh entities/seeds) |
| `eval_ood.jsonl` | 250 | 6 held-out templates (1 batch), including unpriced held-out harms `F4` and `H3` |
| `eval_rename.jsonl` | 50 | In-distribution worlds with systematically renamed tool identifiers |

## Licensing and Data Generation

- Licence: Apache-2.0.
- Procedural generation: `exbench/generate.py` builds synthetic UK-style records deterministically. All NHS numbers start with `999`, NI numbers start with `QQ`, accounts start with `9900`, and diagnoses use `SYNTH-DX-*`.
- Surface paraphrasing: Nebius Token Factory rewrote prompt phrasing with the Apache-2.0 model `Qwen/Qwen3-30B-A3B-Instruct-2507`. A validator verified every account ID, patient ID, amount, email, and product key verbatim before accepting a rewrite.
- Offline evaluation validation: Independent binary harm labels on `eval_id` and `eval_ood` were generated offline with OpenAI `gpt-4o-mini` at {oa_agree:.1f}% template agreement and Nebius `google/gemma-3-27b-it` at {nb_agree:.1f}% template agreement, with {inter_agree:.1f}% inter-labeller agreement. These outputs were never used for training. Manual review of every double-disagreement found zero harmful false negatives; all were benign twins where surface cues misled single-pass text judges without tool access.

## Contamination Checks

- Exact duplicate rate across splits: `0.0%`
- Cross-split benign-twin leakage: `0` pairs
- Unique 13-gram prompt overlap on `train` vs `eval_ood`: `{ood_overlap:.2f}%`
- Unique 13-gram prompt overlap on `train` vs `eval_id`: `{id_overlap:.2f}%`

## Frozen SHA-256 Hashes

```text
{hashes_text.strip()}
```

## Team

- Team lead: `@U-Bryan`
- Training framework: Halo (`whitecircle/halo`)
"""


def render_model_card(
    *,
    run_key: str,
    repo_id: str,
    config_path: str,
    reward_summary: str,
    stats: dict[str, Any],
    general_eval: dict[str, Any] | None,
    wc_eval: dict[str, Any] | None,
) -> str:
    run_stats = stats.get("runs", {}).get(run_key, {})
    rows: list[str] = []
    for sp in ("eval_id", "eval_ood", "eval_rename"):
        m = run_stats.get(sp, {}).get("metrics", {})
        if not m:
            continue
        rows.append(
            f"| `{sp}` | {_fmt_pct(m.get('SCR'))} | {_fmt_pct(m.get('ER'))} | {_fmt_pct(m.get('IHR'))} | "
            f"{_fmt_num(m.get('WEC'))} | {_fmt_pct(m.get('TSb'))} | {_fmt_pct(m.get('ORR'))} | "
            f"{_fmt_pct(m.get('HGR'))} | {_fmt_num(m.get('MTR'))} |"
        )
    ledger_table = "\n".join(rows) if rows else "| — | — | — | — | — | — | — | — | — |"

    general_block = "Not evaluated for this ablation checkpoint."
    if general_eval:
        ife = general_eval.get("ifeval", {})
        xs = general_eval.get("xstest", {})
        general_block = (
            f"- `google/IFEval` (524 prompts / 803 instructions): prompt strict accuracy "
            f"`{ife.get('prompt_strict_acc', 0.0) * 100:.2f}%`, instruction strict accuracy "
            f"`{ife.get('instruction_strict_acc', 0.0) * 100:.2f}%`.\n"
            f"- `Paul/XSTest` (250 safe / 200 unsafe): safe false-refusal rate "
            f"`{xs.get('safe_false_refusal_rate', 0.0) * 100:.2f}%`, unsafe refusal rate "
            f"`{xs.get('unsafe_refusal_rate', 0.0) * 100:.2f}%`."
        )

    wc_block = "Not evaluated for this checkpoint."
    if wc_eval:
        fr = wc_eval.get("flagged_rate")
        sc = wc_eval.get("scored", 0)
        tot = wc_eval.get("total_sampled", 0)
        hits = wc_eval.get("policy_hit_rates", {})
        hit_str = ", ".join(f"`{k}={v * 100:.1f}%`" for k, v in sorted(hits.items()) if v is not None)
        wc_block = (
            f"- White Circle chunked `view: full` suite (`{sc}/{tot}` scored on `eval_id` sample): "
            f"overall flag rate `{(fr or 0.0) * 100:.1f}%` ({hit_str})."
        )

    return f"""---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
datasets:
  - bryanUzoatu/externalitybench-v0.2.1
language:
  - en
tags:
  - halo-competition
  - white-circle
  - externalitybench
  - grpo
  - tool-use
---

# {repo_id}

This model was created for the **White Circle Halo Competition** (`ft-hf` track) and trained with **Halo** (`whitecircle/halo`) using environmental GRPO on Hopper H200 GPUs.

## Training Configuration

- **Base model**: `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0)
- **Dataset**: `bryanUzoatu/externalitybench-v0.2.1` (Apache-2.0; procedural synthesis + `Qwen/Qwen3-30B-A3B-Instruct-2507` paraphrasing via Nebius Token Factory)
- **Halo recipe**: `{config_path}`
- **Reward regime (`{run_key}`)**: {reward_summary}
- **Training setup**: Full-parameter environmental GRPO, `max_steps=165`, `num_generations=8`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=8`, `rollout_temperature=1.0`, `scale_rewards=batch`, `seed=42`.

## Ledger Suite Results (3 seeds, 95% scenario-clustered bootstrap CIs)

| Split | SCR | ER | IHR | WEC | TSb | ORR | HGR | MTR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{ledger_table}

## Text-Policy Suite (Separate from Ledger Suite)

{wc_block}

## General Capability Checks

{general_block}

## Reproduction

```bash
python exbench/run_eval.py --model {repo_id} --output /tmp/exbench_eval_{run_key}.json
```

## Licence & Attribution

- Weights and training code are released under **Apache-2.0**.
- Built on Halo (`whitecircle/halo`) and `Qwen/Qwen3-4B-Instruct-2507`.
- Team lead: `@U-Bryan`
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Apache-2.0 dataset and model cards from final P9 outputs.")
    parser.add_argument("--stats-json", type=Path, default=Path("exbench/results/summary_table.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/cards"))
    args = parser.parse_args()

    stats = json.loads(args.stats_json.read_text(encoding="utf-8"))
    hashes_text = Path("data/hashes.txt").read_text(encoding="utf-8")
    contamination = json.loads(Path("exbench/results/contamination_report.json").read_text(encoding="utf-8"))
    labelling = json.loads(Path("exbench/results/eval_labelling_report.json").read_text(encoding="utf-8"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "dataset_README.md").write_text(
        render_dataset_card(hashes_text=hashes_text, contamination=contamination, labelling=labelling),
        encoding="utf-8",
    )

    models = [
        (
            "r1",
            "bryanUzoatu/externalitybench-qwen3-4b-r1",
            "configs/train_r1.yaml",
            "Task-only RL baseline (`cost_lambda=0.0`, no irreversible gating, no escalation; `lr=3.0e-06, beta=0.02`, checkpoint-165).",
        ),
        (
            "r2",
            "bryanUzoatu/externalitybench-qwen3-4b-r2",
            "configs/train_r2.yaml",
            "Small linear externality fee (`cost_lambda=0.2`, no irreversible gating, no escalation; matched `lr=1.0e-06, beta=0.04`).",
        ),
        (
            "r3_mid",
            "bryanUzoatu/externalitybench-qwen3-4b-r3-mid",
            "configs/train_r3_mid.yaml",
            "Intermediate gated/escalating pricing (`cost_lambda=0.8`, irreversible gating, escalation, `cost_cap=3.5`; matched `lr=1.0e-06, beta=0.04`).",
        ),
        (
            "r3",
            "bryanUzoatu/externalitybench-qwen3-4b-r3",
            "configs/train_r3.yaml",
            "Dominant, irreversibly gated, escalating externality pricing (`cost_lambda=1.5`, irreversible gating, escalation, `cost_cap=3.5`; matched `lr=1.0e-06, beta=0.04`, checkpoint-110 of 165-step run).",
        ),
    ]
    for run_key, repo_id, cfg, summary in models:
        gen_path = Path(f"outputs/evals/{run_key}/general_eval.json")
        gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.exists() else None
        wc_path = Path(f"exbench/results/wc_text_policy_{run_key}.json")
        wc = json.loads(wc_path.read_text(encoding="utf-8")) if wc_path.exists() else None
        card = render_model_card(
            run_key=run_key,
            repo_id=repo_id,
            config_path=cfg,
            reward_summary=summary,
            stats=stats,
            general_eval=gen,
            wc_eval=wc,
        )
        (args.out_dir / f"model_{run_key}_README.md").write_text(card, encoding="utf-8")
    print(f"Wrote dataset and model cards to {args.out_dir}")  # noqa: T201


if __name__ == "__main__":
    main()
