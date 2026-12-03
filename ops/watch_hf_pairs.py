"""Low-rate single-call HF Jobs pair watcher: cancels paired vLLM when trainer terminates (and vice versa)."""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone

from huggingface_hub import HfApi

TERMINAL_STAGES = {"COMPLETED", "ERROR", "CANCELED", "FAILED", "TIMEOUT"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python ops/watch_hf_pairs.py name:trainer_id:vllm_id [...]")

    pairs: dict[str, tuple[str, str]] = {}
    for arg in sys.argv[1:]:
        name, trainer_id, vllm_id = arg.split(":", 2)
        pairs[name] = (trainer_id, vllm_id)

    api = HfApi(token=os.environ["HF_TOKEN"])
    remaining = dict(pairs)
    print(f"[{_now()}] Watching {len(remaining)} HF Jobs pairs (1 list_jobs call / 60s): {list(remaining)}", flush=True)

    while remaining:
        try:
            jobs = {j.id: j for j in api.list_jobs()}
            for name in list(remaining):
                trainer_id, vllm_id = remaining[name]
                tj = jobs.get(trainer_id)
                vj = jobs.get(vllm_id)
                t_stage = tj.status.stage if tj else "UNKNOWN"
                v_stage = vj.status.stage if vj else "UNKNOWN"

                if t_stage in TERMINAL_STAGES:
                    print(f"[{_now()}] {name}: trainer {trainer_id} reached {t_stage}", flush=True)
                    if v_stage not in TERMINAL_STAGES:
                        try:
                            api.cancel_job(job_id=vllm_id)
                            print(f"[{_now()}] {name}: cancelled paired vLLM {vllm_id} (was {v_stage})", flush=True)
                        except Exception as exc:
                            print(f"[{_now()}] {name}: cancel vLLM {vllm_id} warning: {exc}", flush=True)
                    else:
                        print(f"[{_now()}] {name}: paired vLLM {vllm_id} already {v_stage}", flush=True)
                    del remaining[name]
                elif v_stage in TERMINAL_STAGES:
                    print(f"[{_now()}] {name}: vLLM {vllm_id} died early ({v_stage}); cancelling trainer {trainer_id}", flush=True)
                    try:
                        api.cancel_job(job_id=trainer_id)
                    except Exception as exc:
                        print(f"[{_now()}] {name}: cancel trainer {trainer_id} warning: {exc}", flush=True)
                    del remaining[name]
        except Exception as exc:
            print(f"[{_now()}] Transient list_jobs error (will retry in 60s): {exc}", flush=True)

        if remaining:
            time.sleep(60)

    print(f"[{_now()}] All watched HF Jobs pairs finished and paired servers cleaned up.", flush=True)


if __name__ == "__main__":
    main()
