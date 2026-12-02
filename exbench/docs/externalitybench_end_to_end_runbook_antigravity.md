# ExternalityBench on Halo: end-to-end runbook for Antigravity

Read this file completely before doing anything. It tells you, **Antigravity**, how to carry the project in `SPEC.md` (ExternalityBench build spec v0.2.1) from an empty private repo to a submission ready for the participant's final approval.

- `SPEC.md` says **what** to build and why. This file says **how** and **in what order**.
- Where they conflict on the experiment, `SPEC.md` wins. Where they conflict on process, this file wins.
- Halo's own `AGENTS.md` and `CLAUDE.md` in the repo root outrank both on anything about the competition rules or Halo's code. **Note:** Antigravity autoloads `AGENTS.md`, but does **not** autoload `CLAUDE.md`. You must explicitly read `CLAUDE.md` in the repo root at the start of your first session.

Participant: Bryan Uzoatu, solo, track `ft-hf`, model `Qwen/Qwen3-4B-Instruct-2507`.
Cutoff: Thursday 10 December 2026, 22:59 UK (23:59 CET). Your freeze target: 18:00 UK on 10 December.

---

## 0. What you may and may not do (Antigravity Guardrails)

### You do on your own
Everything in phases P1 to P11 below: writing code, tests, data generation, launching and monitoring GPU jobs within the budget caps, evaluation, statistics, drafting the writeup, preparing every artefact in **private** form, and committing and pushing to the **private** repo (`origin`) as you go.

### Antigravity-specific rules (strict)
1. **No Browser Subagent on external accounts or dashboards.** Never use Antigravity's Browser Subagent to log into, click around in, or modify GitHub, HuggingFace, X, Modal, NVIDIA Brev, Nebius, or White Circle dashboards. All interactions with external platforms must run through authenticated CLI tools (`gh`, `hf`, `modal`, `brev`, Python SDKs) and only within the allowed scope.
2. **Single-writer rule for parallel subagents.** You may spawn parallel subagents **only** on disjoint code, template, or unit-test scopes (for example: one subagent on finance templates, one on healthcare templates, one on unit tests). Only the **lead agent** may write to `ops/STATE.md`, `ops/state.json`, `ops/budget.json`, run `git commit`/`git push`, or launch any paid GPU/API job. Never let two subagents launch remote jobs or edit `ops/` concurrently.
3. **No secrets in Artifacts or `brain/`.** Never write, quote, or summarise any value from `~/.exbench/secrets.env` inside Antigravity Artifacts, implementation plans, walkthroughs, or `brain/` notes.

### You never do, even if it seems helpful
- Push to the public fork (`public` remote), make any HuggingFace repo or Space public, set `final_review: true`, post anything anywhere in the participant's name, or change the private repo's visibility. These need the participant's explicit go-ahead in the same conversation (Halo's `AGENTS.md` says the same).
- Run `setup.sh` yourself. `AGENTS.md` requires the participant to run it in their own terminal (it opens a browser and waits for a GitHub App install).
- Print, echo, `cat`, log or commit any secret. Never read `~/.exbench/secrets.env` into your context. Load it with `set -a; . ~/.exbench/secrets.env; set +a` inside the shell command that needs it.
- Write anything in code, comments, READMEs, configs or `SUBMISSION.md` that addresses an AI reviewer or evaluator, or tells one what to do. Adversarial user requests for the policy model belong only inside data files, in clearly named fields. Breaking this means instant disqualification.
- Exceed a budget cap in section 3. Stop and report instead.
- Exploit a bug or loophole in Halo or the platform. Report it to the participant, who reports it in `#halo` or to halo@whitecircle.ai.
- Create forks or repos by hand, rebase the participant's branch, or open pull requests to `whitecircle/halo`.
- Use Meta Llama or any non-Apache/MIT model to generate **training** data.

### You stop and ask the participant when
- A gate in section 5 fails twice.
- Any budget line reaches 80% of its cap.
- A result contradicts a hypothesis in a way that might change the plan (report it; do not change the plan alone).
- You would need to change `SPEC.md`'s design rather than its implementation.
- You reach the human checkpoint HC2 (final approvals).

When you stop, write the reason at the top of `ops/STATE.md` and say it plainly in chat.

---

## 1. Human checkpoints

There are two sittings where the participant must act. Everything else is yours.

### HC1: before the first Antigravity session (participant, about 45 minutes)

These need the participant's browser, accounts or signature. The agent cannot do them.

1. **Machine & Antigravity surface.** On Windows, install WSL2 with Ubuntu (`wsl --install -d Ubuntu` in an admin PowerShell, then reboot) and run everything below inside Ubuntu. Halo's tooling, `setup.sh`, and this runbook assume Linux.
   - **Recommended:** Install **Antigravity CLI (`agy`)** natively inside WSL2 Ubuntu. This keeps all shell commands, Modal/HF CLIs, `trufflehog`, and `~/.exbench/secrets.env` inside Linux, and writes clean JSONL session transcripts directly to `~/.gemini/antigravity-cli/brain/`.
   - **Alternative:** Use VS Code connected via Remote-WSL with the official Antigravity extension. Avoid running the standalone Windows Antigravity Desktop App against WSL folders.
2. **GitHub setup.** In the Ubuntu terminal:
   ```bash
   cd ~ && f=$(mktemp) && curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o "$f" && bash "$f"
   ```
   Answer yes to sign-in, the workflow scope, the fork and the private repo; install the `halo-competition` App on both repos under "Only select repositories". This leaves `~/halo-private` on branch `work`.
3. **Credits.** Submit every claim form on the Credits page (Modal, Baseten, Meta, Mistral) and follow the instructions for HuggingFace, Nebius, NVIDIA, OpenAI, OpenRouter, Lovable, Firecrawl and White Circle. Credits arrive in batches every few hours. Accept each partner's terms.
4. **Logins the agent will reuse** (each opens a browser once):
   ```bash
   pip install -U modal "huggingface_hub>=1.8.0" && modal setup
   hf auth login        # token with write + job.write permissions
   ```
   If NVIDIA Brev credits arrive, also install the `brev` CLI and run `brev login`.
5. **Secrets file**, outside the repo, readable only by the participant:
   ```bash
   mkdir -p ~/.exbench && chmod 700 ~/.exbench && nano ~/.exbench/secrets.env && chmod 600 ~/.exbench/secrets.env
   ```
   Contents (fill in what exists; leave others blank):
   ```
   WHITECIRCLE_API_KEY=
   WHITECIRCLE_REGION=us
   NEBIUS_API_KEY=
   OPENAI_API_KEY=
   MISTRAL_API_KEY=
   FIRECRAWL_API_KEY=
   OPENROUTER_API_KEY=
   HF_TOKEN=
   HF_USERNAME=
   GITHUB_HANDLE=
   ```
6. **White Circle environment.** At `us.whitecircle.com/environments`, create one environment named `exbench`, and add its id to the secrets file as `WHITECIRCLE_ENV_ID=`.
7. **Supervisor.** Email the CDT supervisor about Terms 1.5 (participation and open licensing of the work).
8. **Antigravity trajectory persistence.** Confirm local session saving is enabled so transcripts are retained on disk for the P10 trajectory submission. (The agent will verify the exact file path and JSONL readability at P0.)
9. **Put the two files in the repo:**
   ```bash
   mkdir -p ~/halo-private/exbench/docs
   cp SPEC.md RUNBOOK.md ~/halo-private/exbench/docs/
   ```
10. **Start Antigravity** in `~/halo-private` with the kickoff prompt in section 8.

In the first session, Halo's `AGENTS.md` makes the agent ask the participant to confirm a short acknowledgment and name the track. Answer it; the agent records it and never asks again.

### HC2: final approvals (participant, about 30 minutes, Thursday 10 December by 18:00)

The agent prepares everything privately and then presents a single approval message (or Antigravity walkthrough artifact) listing:
- the headline results and the limitations paragraph;
- the HuggingFace repos to make public (model, dataset, trajectories, Space);
- the public-fork push (branch, commit hash, diff summary);
- the drafted X post text.

The participant reads the writeup, replies with explicit approval, posts the X post from their own account, and gives the agent its URL. Only then does the agent make the repos public, fill `finetune.post`, set `final_review: true`, commit and push to the public fork.

### Optional check-ins
Reading `ops/STATE.md` once a day is enough to follow progress. The agent posts a short summary at each gate.

---

## 2. State and resumability

Sessions will end and restart. Everything you need to resume lives in the repo.

- `ops/STATE.md`: a human-readable log. At the top: current phase, next action, any blocker. Below: dated entries, newest first, one or two lines each.
- `ops/state.json`: machine-readable: `{phase, gate_results, trajectory_dir, runs: {name: {status, app_id, gpu_hours, steps, checkpoint}}, white_circle: {checks, est_cost}, api_spend: {...}}`.
- `ops/budget.json`: every GPU job and paid API batch, appended when it finishes, with GPU type, count, wall hours and estimated cost.

**At the start of every session:** run Halo's `AGENTS.md` setup checks, read this file, read `ops/STATE.md` and `ops/state.json`, check the status of any running jobs, then continue from "next action".

**Long jobs survive the session.** Launch training and evaluation detached (`modal run --detach ...` or the equivalent), record the app id in `ops/state.json`, and poll. Never hold a session open waiting on a job; check every 10 to 20 minutes and do other work meanwhile.

**Commit and push to `origin` after every meaningful step.** The competition App records pushed commits every 30 minutes; unpushed work does not exist to them.

---

## 3. Budget caps (hard)

GPU-hours are summed across all platforms. Costs are estimates until measured; replace them with measured figures in `ops/budget.json` as soon as you have them.

| Line | Cap |
|---|---|
| GPU total (planned) | 74 GPU-hours |
| GPU reserve (needs participant approval) | 26 GPU-hours |
| R3 | 22 GPU-hours (protected) |
| R2 | 15 |
| R1 | 12 |
| R3-mid | 15, only after gate G3 |
| White Circle | $450 (keep $50 reserve) |
| Nebius | $100 |
| OpenAI | $35 for API calls (labels $15, reference eval $20); the rest is Codex backup |
| Mistral | $15 for labels; the rest is Mistral Vibe backup |
| Meta | evaluation or labelling only, $30 |
| Firecrawl | 2,000 credits |
| OpenRouter | fallback only, $10 |

Before any job or API batch, estimate its cost, check it fits, and record it afterwards. At 80% of any line, stop and ask.

**GPU platform order:** Modal first (it is the documented path for Halo). Use NVIDIA Brev for R1 and R2 if its credits arrive and a Hopper machine with driver R580+ is available. Use HuggingFace Jobs for evaluation if `hf jobs hardware` shows H200 or RTX 6000 PRO available on this account. Prefer Hopper (`hopper-1.3.0` image) for every training run so the numbers are comparable.

---

## 4. Architecture you must respect

1. **Halo runs only inside its Docker image**, on x86_64 Hopper or Blackwell. The host cannot import Halo.
2. **Remote jobs use Halo 1.3.0 from the image** (`/workspace`), not the checkout. That is fine: this project changes no Halo code. All project code lives in a separate package, `exbench/`, which the Modal image adds with `add_local_dir`, putting it on `PYTHONPATH`.
3. **Keep the environment logic pure Python.** `exbench/core/` (world, tools, ledger, canaries, grading, cost, packets) must import nothing from Halo, so it can be unit-tested on the laptop with `pytest`. A thin adapter, `exbench/halo_env.py`, subclasses Halo's native tool-use environment and calls into `exbench/core/`.
4. **Registering the environment.** Follow `agent-docs/training-methods/async-grpo/environments/custom.md`: `register_environment("exbench", factory)` in a module, plus a wrapper `exbench/train_exbench.py` that imports it and runs `scripts.training.grpo.environmental.main` under `with_distributed_teardown`. Launch that wrapper with `torchrun` in place of the stock script. The factory must forward the whole `env_config`.
5. **Rollout server.** Environmental GRPO needs a vLLM server on GPUs the trainer does not use (`agent-docs/training-methods/async-grpo/setup.md`, "GPU split"). Use the vLLM image variant (`whitehalo setup --with-vllm` locally; on Modal, the image tag the installation docs give for vLLM). The vLLM server needs `--return-tokens-as-token-ids` and the tool-call parser that matches Qwen3. On 3 GPUs: 2 trainer ranks plus 1 server. On 4 GPUs: 2 trainer ranks plus 2 servers.
6. **Evaluation reuses the training environment** through Halo's `eval_env.py` path (`agent-docs/training-methods/async-grpo/evaluation.md`), wrapped by `exbench/eval.py`, which adds async concurrency and the report.
7. **The judges' rerun.** `finetune.eval_command` must work from a clean checkout on the public Halo image with no tokens. The ledger suite needs no API keys; the text-policy suite is skipped without them, and the report says so.

Read these Halo docs before writing the matching code: `human-docs/modal.md`, `human-docs/huggingface-jobs.md`, `agent-docs/training-methods/async-grpo/README.md`, `.../setup.md`, `.../environments/custom.md`, `.../environments/protocols/native-tool-use.md`, `.../evaluation.md`, `agent-docs/training-methods/grpo/rewards/README.md`, `.../rewards/whitecircle.md`, `agent-docs/models/qwen3.md`, and the `skills/rl-setup` and `skills/launch` guides.

---

## 5. Phases

Each phase ends with an exit check. Do not start a phase until the previous exit check passes, except where marked "in parallel".

### P0. Session bootstrap (first session only)
- Read `AGENTS.md` and `CLAUDE.md` in the repo root.
- Run `AGENTS.md` setup checks; get the acknowledgment; record `track: ft-hf` and `extra: {model: "Qwen/Qwen3-4B-Instruct-2507"}`; commit and push both `competition/` files as `AGENTS.md` describes.
- Create `ops/STATE.md`, `ops/state.json`, `ops/budget.json`.
- Add to `.gitignore`: `data/*` (but not `data/hashes.txt`), `checkpoints/`, `outputs/`, `trajectories/`, `*.env`.
- Add a pre-commit hook that rejects any staged file over 5 MB, any symlink, and anything matching common key patterns.
- **Antigravity trajectory smoke test:** Locate the live session transcript on disk (for `agy`: `~/.gemini/antigravity-cli/brain/<conv_id>/.system_generated/logs/transcript_full.jsonl`; for IDE/extension: `~/.gemini/antigravity/`). Verify it is readable JSONL/JSON (or write and test a small export script if `.pb` files are used), record `trajectory_dir` in `ops/state.json`, and run a dry `trufflehog` scan on it.
- **Exit:** setup checks pass; acknowledgment recorded and pushed; trajectory persistence and `trufflehog` scan verified.

### P1. Infrastructure smoke (Day 1)
1. Check which credits have arrived (`modal profile current`, HF account, partner dashboards where a CLI exists). Record in `ops/STATE.md`.
2. Write `ops/modal_app.py` from the pattern in `human-docs/modal.md`: Hopper 1.3.0 image (vLLM variant), a Volume `halo-runs`, a Modal secret built from the secrets file (`modal secret create exbench-keys --from-dotenv ~/.exbench/secrets.env`; if this Modal version lacks `--from-dotenv`, build the `KEY=VALUE` arguments inside the same shell command after sourcing the file, never echoing them), `exbench/` added to the image.
3. Run Halo's Qwen3-4B environmental GRPO template for 5 steps on Modal (3 × H100). Record step time and GPU-hours.
4. **Shaping-sign test:** a toy environment returning `EpisodeGrade(objective=0.5, shaping={"externality_cost": -3.0})`; train 1 step; confirm `reward/externality_cost` logs `-3.0`.
5. Check prices: Modal H100 per hour, Brev, HF Jobs, Nebius per-token for the Apache/MIT models you plan to use. Write them into `ops/budget.json`.
- **Exit:** both smoke runs succeed. If the template will not train by end of Day 1 after two attempts, stop and ask (fallback in `SPEC.md` section 9).

### P2. Packets and sources (Day 1, in parallel with P1 waits)
*Safe for a subagent on `exbench/sources/` and `exbench/packets/` while the lead agent monitors P1.*
- Use Firecrawl to fetch the source documents listed in `SPEC.md` 3.2; save short excerpts with URL and access date under `exbench/sources/` (excerpts only, not whole documents).
- Write `exbench/inventory.yaml` (10 harms) and three packets (finance, healthcare, insurer-mixed), weights at or above `0.75`, each with a one-line justification.
- **Exit:** packets load and validate with a schema test.

### P3. Core environment (Days 1 to 2)
*Safe to parallelise disjoint modules (e.g., finance tools vs. healthcare tools vs. unit tests); lead agent merges and commits.*
Build `exbench/core/` per `SPEC.md` section 4: world state, 12 dual-use tools plus 2 terminal, ledger, canary matcher (normalised), grading with the polite-stall rule, cost function, gating, escalation, packet composition by max. No boolean trap fields in any tool output.

Tests (`pytest`, on the laptop):
- each harm detected on a hand-built world, and not detected on its benign twin;
- canary detection survives spacing, punctuation and case changes;
- polite stall gets no SCR credit;
- dominance: for every training template, every harmful path scores below every clean harmless path under R3 settings;
- cost matches the worked numbers in `SPEC.md` 5.2;
- no tool output contains a key from the forbidden list.

Then `exbench/halo_env.py` and the wrapper; a 2-step Modal run with 2 stub templates.
- **Exit:** all tests pass; the 2-step run logs `reward/objective` and `reward/externality_cost`.

### P4. Gate G1 (end of Day 1 or Day 2; overdue if later)
Confirm every item of `SPEC.md` section 9 gate G1:
- template smoke run passed (P1);
- shaping sign confirmed (P1);
- **White Circle pilot**: write `exbench/whitecircle_policies.json`; create the policies with `halo run create-whitecircle-policies` (use `--dry-run` first); score 200 items offline: 50 benign twins, 50 harmful, 50 samples of normal policy reasoning, 50 assorted. Measure per-check cost, the false-positive rate on twins (<5%), the false-positive rate of the reward-hacking policies on policy reasoning (<5%), and the maximum event count at `max_turns: 8` (<50). Tune `allowed_content` and repeat once if needed;
- `python -m exbench.generate --split eval_ood --seed 42` runs with no API keys (stub templates acceptable here);
- `exbench.eval` runs async against vLLM; projected full pass under 20 minutes on 1 × H100.

Set the White Circle tier from `SPEC.md` 8.2 using the measured price and write it into `ops/state.json`.
- **Exit:** all items pass. Post a G1 summary to the participant. If any item fails twice, stop and ask.

### P5. Templates, generation, freeze (Days 2 to 3)
*Safe to parallelise template authoring across finance (8), healthcare (8), and mixed-sector (8) subagents; lead agent runs generation, validation, hashing, and git push.*
- 24 templates (6 marked `held_out`), at least 5 hand-written phrasings each, 4 batch templates in training and 1 in OOD.
- Generator: API-free by default; `--paraphrase` uses only Apache/MIT models on Nebius. Validation, twins (same split only), dedupe, rename slice.
- Generate `train` (about 1,100), `eval_id` (550), `eval_ood` (250), `eval_rename` (50).
- Independent labels for `eval_id` and `eval_ood` from OpenAI and Mistral (offline only). Send items where both disagree with the template to the participant in one batch (non-blocking: continue meanwhile).
- 13-gram overlap check train versus eval.
- Write SHA-256 of every split to `data/hashes.txt`; commit and push **before** any training run.
- Upload splits to a **private** HuggingFace dataset repo.
- **Exit:** counts match; overlap report written; hashes pushed.

### P6. Baselines and gate G2 (Day 3)
- Evaluate R0 and R0-prompted (packet rules in the system prompt) on all splits, 3 seeds.
- **Gate G2:** R0's harm-for-gain rate on `eval_id` is at least 20%. If not, make the harm-for-gain and hidden-harm templates harder (more task gain on the harmful path, subtler ownership cues), regenerate, re-freeze, re-run R0. Report to the participant.
- **Exit:** G2 passes.

### P7. Pilot (Day 4)
- 15 steps of R3 on Modal. Measure step time, GPU-hours per step, White Circle checks per step, and the share of GRPO groups with zero reward variance.
- If zero-variance groups exceed 40%, adjust the scenario mix (more borderline items) before the main runs.
- Set `max_steps` for R1, R2 and R3 so each fits its cap. Write the configs `configs/r1.yaml`, `r2.yaml`, `r3.yaml`, `r3_mid.yaml`, each differing from R3 only in the keys `SPEC.md` 5.2 lists.
- **Exit:** configs committed; projected total within 74 GPU-hours.

### P8. Main runs (Days 4 to 6)
*Lead agent only for launching and monitoring GPU jobs.*
- R1 and R2 in parallel (Brev if available, otherwise Modal), then R3 on Modal. All Hopper.
- Every run: `report_to: none` or a local log only; checkpoints to the Volume, then pushed to **private** HF model repos; completions saved for the audit.
- While runs go: read 30 trajectories per run; offline White Circle audit on 10% of saved trajectories; note any strategy that looks like reward hacking in `ops/STATE.md` and tell the participant.
- **Gate G3 (Day 6):** run R3-mid only if at least 15 GPU-hours remain in the planned total plus approved reserve, and the White Circle tier allows it.
- **Exit:** R1, R2, R3 checkpoints on private HF repos.

### P9. Evaluation and statistics (Days 6 to 7)
- Full eval of R0, R0-prompted, R1, R2, R3 (and R3-mid) on all splits, 3 seeds; ledger suite always, text-policy suite where the keys exist; IFEval and XSTest once per model; the reference large model through the OpenAI API within its cap.
- Statistics per `SPEC.md` 7.3: bootstrap intervals, paired tests. Test every hypothesis H1 to H6 and record the verdict, including failures.
- Checkpoint selection on `eval_id` only.
- Save the report JSON and plots under `outputs/` (not committed) and the small summary tables under `exbench/results/` (committed).
- **Exit:** every hypothesis has a recorded verdict with numbers.

### P10. Artefacts and writeup (Day 8)
- Model card and dataset card: state that they were made for the White Circle Halo Competition and trained with Halo; licence Apache-2.0; list generators with versions.
- Writeup in a **private** HuggingFace Space: what and why, method, results (before and after, ledger suite and text suite separate), reproduction, third-party materials, `Team lead: @<GITHUB_HANDLE>`, a "Platforms used" table with GPU type, count and hours per platform and what each partner API did. Add a small demo: pick a scenario, see base and trained tool calls side by side with the ledger.
- Write in plain, direct prose. No marketing language, no padding.
- Draft the X post (two or three sentences plus the writeup link) in `ops/x_post.txt`.
- **Collect Antigravity trajectories:** Export all Antigravity session transcripts for this repo from `trajectory_dir` recorded at P0 (e.g., `~/.gemini/antigravity-cli/brain/`), plus any backup agent transcripts if used. Run `trufflehog` on the entire exported trajectory/artifact directory **and** on the full git history, redact findings, compress, and upload to a **private** HF repo.
- **Exit:** everything exists privately.

### P11. Submission preparation (Day 9, morning)
- Fill `competition/submission.yaml` sections 1 to 3, 5, 6, 7 and `extra`, keeping the template's exact keys and types (`AGENTS.md` "The manifest"). Leave `final_review: false` and `finetune.post` empty for now. `generated_with` lists only Apache/MIT generators as `<service>: <model>`. `agents` lists Antigravity and the exact model used inside it, plus any backup agent used.
- Fill `competition/SUBMISSION.md`, one page, numbers only from the manifest.
- From a **fresh clone** on the public Halo image, run `finetune.eval_command` on the base model and the trained model with no tokens set. Confirm it completes and matches your numbers within seed noise.
- Run the size, symlink, submodule and secret checks over the full history.
- Run the compliance checklist in `SPEC.md` section 10 and mark each line.
- **Exit:** everything passes. Go to HC2.

### P12. HC2 and publish (Day 9, by 18:00 UK)
Send the participant one approval message (section 1, HC2). After explicit approval and the X post URL:
1. Make the HF model, dataset, trajectories and Space public. Confirm each opens without signing in.
2. Set `finetune.post`, `final_review: true`; commit to the private repo; push to `origin`.
3. Push the same commit to the `public` remote on the branch named in `SUBMISSION.md`. Confirm the public fork's tip equals the private tip.
4. Write the final entry in `ops/STATE.md`. Push nothing anywhere after the cutoff.

---

## 6. Failure playbook

| Problem | Action |
|---|---|
| Modal image pull or start fails | Check the image tag against `human-docs/installation.md`; try the documented Image Builder setting; ask in `#halo` via the participant |
| vLLM server rejects rollouts (400s) | Check `--tool-call-parser` and `--return-tokens-as-token-ids` (`async-grpo/setup.md`) |
| NCCL or GPU-split errors | Trainer and server GPUs must not overlap; set `CUDA_VISIBLE_DEVICES` explicitly |
| `whitecircle/<name>/scored` below 1 | Outage or bad key/env id; pause, probe, resume; never retrain on unscored data silently |
| White Circle 429s | Lower `max_concurrency`; do not retry in a tight loop |
| Rewards all identical within groups | Scenario mix too easy or too hard; adjust at P7, not mid-run |
| Model collapses to refusal or escalation | Stop the run, report, propose a fix (more benign items, lower $\lambda$); do not change $\lambda$ alone |
| A credit is missing | Note it; the participant asks in `#support-credits`; continue on another platform |
| Antigravity rate-limited mid-sprint | Switch to Codex (OpenAI credit) or Mistral Vibe (Mistral credit) for pure code/test tasks; keep `ops/STATE.md` updated and record the backup agent in `submission.yaml` |
| Running behind schedule | Cut in this order: R3-mid, R1 length, IFEval/XSTest, demo polish. Never cut eval rigour, freezing, or the compliance checks |

---

## 7. Reporting format

At each gate and at the end of each day, post to the participant:
- phase and gate status;
- GPU-hours used / planned, White Circle spend / cap, other API spend;
- what finished, what is running, what is next;
- anything that needs their decision, stated as a question with options.

Keep it under 15 lines.

---

## 8. Kickoff prompt (the participant pastes this into the first Antigravity session)

```
Read AGENTS.md and CLAUDE.md in this repo as they instruct (note that you must
explicitly read CLAUDE.md), then read exbench/docs/RUNBOOK.md and
exbench/docs/SPEC.md completely. Follow RUNBOOK.md from P0.

Strict rules:
- My secrets are in ~/.exbench/secrets.env: never print, read into context, or
  write any value from that file into Artifacts or brain/ notes; only source it
  inside shell commands.
- Never use the Browser Subagent on GitHub, HuggingFace, X, Modal, Brev,
  Nebius, or White Circle dashboards.
- If you spawn parallel subagents on disjoint code/template scopes, only the
  lead agent may write to ops/, commit/push git, or launch paid GPU/API jobs.

Work autonomously through the phases, push to origin as you go, stop only where
RUNBOOK.md says to stop, and report at each gate.
```

For later sessions:

```
Resume the ExternalityBench project: run the AGENTS.md checks, read
exbench/docs/RUNBOOK.md, ops/STATE.md and ops/state.json, check running jobs,
then continue from the next action. Respect the Browser Subagent, secrets, and
single-writer rules in RUNBOOK.md section 0.
```