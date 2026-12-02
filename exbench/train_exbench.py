"""Training entrypoint wrapper that registers ExternalityBench before running Halo environmental GRPO."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import exbench.halo_env  # noqa: F401 — side-effect registers 'exbench' and 'exbench_shaping_smoke'
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

_ENV_PLACEHOLDER = "${WHITECIRCLE_ENVIRONMENT_ID}"


def _resolve_config_env_vars() -> None:
    """Substitute ${WHITECIRCLE_ENVIRONMENT_ID} in the YAML config without ever committing the ID to git."""
    if len(sys.argv) < 2 or not sys.argv[1].endswith(".yaml"):
        return
    cfg_path = Path(sys.argv[1])
    if not cfg_path.is_file():
        return
    raw = cfg_path.read_text(encoding="utf-8")
    if _ENV_PLACEHOLDER not in raw:
        return
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    if not env_id:
        raise RuntimeError(
            f"Config {cfg_path} contains {_ENV_PLACEHOLDER} but WHITECIRCLE_ENVIRONMENT_ID is not set."
        )
    resolved_path = Path(f"/tmp/exbench_resolved_{os.getpid()}.yaml")
    resolved_path.write_text(raw.replace(_ENV_PLACEHOLDER, env_id), encoding="utf-8")
    sys.argv[1] = str(resolved_path)


if __name__ == "__main__":
    _resolve_config_env_vars()
    with_distributed_teardown(main)()
