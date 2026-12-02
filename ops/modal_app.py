"""Modal app scaffold for ExternalityBench (Hopper 1.3.0, Volume v2, exbench mounted on PYTHONPATH).

Note: Per human-docs/modal.md ("Online and environmental GRPO"), Modal has no multi-container
vLLM-sidecar + trainer recipe for environmental GRPO; use ops/hf_jobs_launch.py (HF Jobs
network groups) for live vLLM + Halo environmental GRPO training, and use this Modal app for
standalone vLLM async evaluation (exbench.eval) or single-container jobs once Modal credits arrive.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "exbench-halo"
HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

trainer_image = (
    modal.Image.from_registry(HALO_HOPPER_IMAGE)
    .entrypoint([])
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace:/exbench_root",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir("exbench", remote_path="/exbench_root/exbench")
    .add_local_dir("configs", remote_path="/exbench_root/configs")
)


@app.function(
    image=trainer_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("exbench-keys")],
    timeout=2 * 3600,
)
def run_in_halo(command: list[str]) -> int:
    """Run an arbitrary command inside the Halo 1.3.0 Hopper image with exbench on PYTHONPATH."""
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "outputs"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    proc = subprocess.run(command, check=False)
    volume.commit()
    return proc.returncode


@app.local_entrypoint()
def main(cmd: str = "python -c 'import exbench.halo_env; print(\"exbench Halo adapter OK\")'") -> None:
    rc = run_in_halo.remote(["bash", "-lc", cmd])
    if rc != 0:
        raise SystemExit(rc)
