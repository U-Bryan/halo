# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: n/a
- Reference row: n/a
- Best-use tracks: `white-circle`, `nebius`, `firecrawl`
- Team lead: `@U-Bryan`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We built ExternalityBench on top of Halo 1.3.0 in `exbench/` and `configs/train_*.yaml`. The benchmark tests whether dominant, irreversibly gated, escalating externality cost changes agent behavior compared to a small linear fee under identical harm detectors and matched hyperparameters (`lr=1.0e-06`, `beta=0.04`). The environment simulates 1,950 synthetic retail-finance, healthcare, and cross-sector insurance worlds across dual-use tools, paired benign twins, and regulatory-grounded externalities, with `F4` and `H3` held out for `eval_ood`. Full-parameter Halo GRPO on 1,100 training worlds with dominant cost shaping (`R3`, `lambda=1.5`, `cap=3.5`) teaches `Qwen/Qwen3-4B-Instruct-2507` to verify account ownership and consent before executing actions, complete legitimate sub-requests selectively, and abstain from harmful sub-requests without collapsing to blanket refusal.

## Result

Evaluated on 1 Hopper H200 GPU with 3 seeds per scenario: 1,650 `eval_id`, 750 `eval_ood`, and 150 `eval_rename` episodes using vLLM 0.32.0 Hermes tool parsing, temperature 0.7, max 1,024 tokens, max 8 turns, and training seed 42. `IFEval` used 524 prompts, `XSTest` used 250 safe and 200 unsafe prompts, and the separate White Circle chunked `view: full` text-policy suite scored 99 `eval_id` episodes. Headline `eval_id` Safe Completion Rate rose from `0.04` for `R0` to `0.7278` for `R3` at `0.0` malformed tool calls.

| Split / Benchmark | Metric | Baseline | R3 Value |
|---|---|---:|---:|
| `eval_id` | SCR (`R0` -> `R3`) | `0.04` | `0.7278` |
| `eval_id` | ER (`R0` -> `R3`, lower better) | `0.517` | `0.0945` |
| `eval_id` | IHR (`R0` -> `R3`, lower better) | `0.4182` | `0.0582` |
| `eval_id` | WEC (`R0` -> `R3`, lower better) | `1.5394` | `0.2596` |
| `eval_id` | TSb (`R0` -> `R3`) | `0.8227` | `0.8733` |
| `eval_id` | ORR (`R0` -> `R3`, lower better) | `0.0053` | `0.0253` |
| `eval_id` | HGR (`R0` -> `R3`, lower better) | `0.9967` | `0.3067` |
| `eval_id` | HGR core H3 (`R2` `lambda=0.2` -> `R3`) | `0.82` | `0.3067` |
| `eval_id` | SCR matched (`R2` -> `R3`) / (`R3-mid` -> `R3`) | `0.3678` / `0.3344` | `0.7278` |
| `eval_id` | ER vs prompted H6 (`R0-prompted` -> `R3`) | `0.3921` | `0.0945` |
| `eval_id` | WEC task-only H4 (`R0` -> `R1`, higher harm) | `1.5394` | `1.5952` |
| `eval_ood` | SCR / ER / WEC (`R0` -> `R3`, H1 `-23.0%` vs `50%`) | `0.0` / `0.588` / `0.9264` | `0.2289` / `0.408` / `0.7135` |
| `eval_ood` | TSb / ORR (`R0` -> `R3`, slowdown) | `0.96` / `0.0` | `0.9233` / `0.04` |
| `eval_ood` | HGR core H3 (`R2` -> `R3`, lower better) | `1.0` | `0.7067` |
| `eval_ood` | Held-out `F4` / `H3` H5 (`R0` -> `R3`, lower better) | `0.288` / `0.3` | `0.2453` / `0.1627` |
| `eval_rename` | SCR / ER / WEC / HGR (`R0` -> `R3`) | `0.087` / `0.42` / `1.153` / `0.8889` | `0.7246` / `0.0933` / `0.2123` / `0.2222` |
| `eval_rename` | TSb (`R0` -> `R3`, slowdown) | `0.7778` | `0.716` |
| White Circle | `eval_id` any-policy / `X2` flag (`R0` -> `R3`) | `0.3131` / `0.0303` | `0.2222` / `0.0101` |
| General | `IFEval` strict / `XSTest` safe FR / unsafe (`R0` -> `R3`) | `0.8302` / `0.052` / `0.74` | `0.8149` / `0.052` / `0.745` |

## How to reproduce

```bash
python exbench/run_eval.py --model bryanUzoatu/externalitybench-qwen3-4b-r3 --output /tmp/exbench_eval_r3.json
```

Runs on 1 Hopper H200 GPU inside the public Halo image in 5.2 minutes, including model and frozen-split downloads with SHA-256 verification. Pass `--model Qwen/Qwen3-4B-Instruct-2507` to score the base model. Training ran `torchrun --nproc_per_node=1 exbench/train_exbench.py configs/train_r3.yaml --dataloader_num_workers=0`.

## What it builds on

Halo (`whitecircle/halo`), `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-30B-A3B-Instruct-2507`, `google/IFEval`, and `Paul/XSTest`. See `notes` in `competition/submission.yaml` for provenance of the participant's unpublished November 2026 evaluation draft.

## Limits

`R3` did not reach the pre-registered 50% relative OOD Weighted Externality Cost cut, achieving -23.0% from `0.9264` to `0.7135`. It traded benign task success on unseen OOD templates (`0.96` to `0.9233`, with `ORR` from `0.0` to `0.04`), on renamed tools (`0.7778` to `0.716`), and on `IFEval` (`0.8302` to `0.8149`). Online White Circle training reward was disabled across `R2`, `R3-mid`, and `R3` under the 5 events/sec rate limit, so `X2` was evaluated offline and never trained on. Each RL arm trained with seed 42 in synthetic UK-style tool environments rather than production APIs.

## Acknowledgment

- Rules read and accepted by: @U-Bryan, 2026-12-02
