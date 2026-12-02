"""Training entrypoint wrapper that registers ExternalityBench before running Halo environmental GRPO."""

from __future__ import annotations

import exbench.halo_env  # noqa: F401 — side-effect registers 'exbench' and 'exbench_shaping_smoke'
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
