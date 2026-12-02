# ExternalityBench Operations State

- **Current phase**: P3 local complete -> P4 (White Circle 200-check pilot) -> P1 GPU smoke readiness check
- **Next action**: Author `exbench/whitecircle_policies.json`, sync via Halo's `create_whitecircle_policies.py` (`--dry-run` first), run the 200-check White Circle pilot (50 twins, 50 harmful, 50 policy reasoning, 50 assorted), measure price/FP/event-count, and set White Circle tier in `ops/state.json`.
- **Blockers / pending items**: Modal, NVIDIA Brev, and Mistral credits pending approval; HF Jobs (`h200`/`h200x2`/`h200x4` with `--network-group`, 150 credits), White Circle, Nebius, Firecrawl (11,377 credits left), and OpenAI are active.

## Log (newest first)
- 2026-12-02 18:09 UTC: P3 local complete — built pure-Python `exbench/core/` (canaries, ledger, world, 12 dual-use + 2 terminal tools, grading/polite-stall, cost/gating/escalation, forbidden trap-key guard, rename slice), 10 starter templates, API-free `exbench/generate.py`, `exbench/halo_env.py`, `exbench/train_exbench.py`, and `exbench/eval.py`. 22/22 pytest passed, ruff clean, `exbench.generate --split eval_ood --seed 42` passed with zero API keys (Gate G1 item 4 passed).
- 2026-12-02 18:00 UTC: P2 complete — scraped 8 verified regulatory excerpts via Firecrawl v2 (23/2,000 credits used), authored `exbench/inventory.yaml` (10 harms, F4 & H3 held out) and 3 sector packets (`finance_retail_v0`, `healthcare_hospital_v0`, `insurer_mixed_v0` composed by max with weight floor 0.75); 5/5 schema pytest tests and ruff pass.
- 2026-12-02 17:52 UTC: P0 bootstrap completed — setup checks passed, acknowledgment recorded (`@U-Bryan`, `ft-hf`, `Qwen/Qwen3-4B-Instruct-2507`) and pushed to `origin/work`, `.gitignore` and 5 MB/symlink/secret pre-commit hook installed, Antigravity trajectory JSONL verified readable, `trufflehog` 3.100.1 installed and dry-scanned.
