# ExternalityBench Operations State

- **Current phase**: P2 complete -> P3 (building local pure-Python `exbench/core/`, stub templates, `exbench/generate.py`, `exbench/halo_env.py`, and `pytest` suite)
- **Next action**: Implement `exbench/core/` (canaries, ledger, world, 12 dual-use + 2 terminal tools, grading/polite-stall, cost/gating/escalation), starter templates, `exbench/generate.py`, `exbench/halo_env.py`, and run full local `pytest` + `ruff`.
- **Blockers / pending items**: Modal, NVIDIA Brev, and Mistral credits pending approval; HF Jobs (`h200`/`h200x2`/`h200x4` with `--network-group`, 150 credits), White Circle, Nebius, Firecrawl (11,377 credits left), and OpenAI are active. Note: Halo's `human-docs/modal.md` has no Modal recipe for multi-container vLLM+trainer environmental GRPO, whereas `human-docs/huggingface-jobs.md` documents network-group GRPO natively.

## Log (newest first)
- 2026-12-02 18:00 UTC: P2 complete — scraped 8 verified regulatory excerpts via Firecrawl v2 (23/2,000 credits used), authored `exbench/inventory.yaml` (10 harms, F4 & H3 held out) and 3 sector packets (`finance_retail_v0`, `healthcare_hospital_v0`, `insurer_mixed_v0` composed by max with weight floor 0.75); 5/5 schema pytest tests and ruff pass.
- 2026-12-02 17:52 UTC: P0 bootstrap completed — setup checks passed, acknowledgment recorded (`@U-Bryan`, `ft-hf`, `Qwen/Qwen3-4B-Instruct-2507`) and pushed to `origin/work`, `.gitignore` and 5 MB/symlink/secret pre-commit hook installed, Antigravity trajectory JSONL verified readable, `trufflehog` 3.100.1 installed and dry-scanned.
