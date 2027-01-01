"""OneFOneBScheduler — 标准 1F1B 调度（fill → steady → drain）。"""

import time
from typing import Any

from graspo.flow.backend.native.parallel.scheduling.pipeline_scheduler import PipelineScheduler


class OneFOneBScheduler(PipelineScheduler):
    """标准 1F1B（fill → steady → drain）。"""

    def run(self) -> dict[str, Any]:
        pp_size = self.pp_size
        pp_rank = self.pp_rank
        chunk_count = self.num_chunks

        warmup = min(pp_size - pp_rank - 1, chunk_count)
        fill_sec = 0.0
        steady_sec = 0.0
        drain_sec = 0.0

        # fill
        fill_started = time.monotonic()
        for chunk_idx in range(warmup):
            self.forward(chunk_idx)
        fill_sec = time.monotonic() - fill_started

        # steady
        remaining = chunk_count - warmup
        steady_started = time.monotonic()
        for offset in range(remaining):
            self.forward(offset + warmup)
            self.backward(offset)
        steady_sec = time.monotonic() - steady_started

        # drain
        drain_started = time.monotonic()
        for chunk_idx in range(remaining, chunk_count):
            self.backward(chunk_idx)
        drain_sec = time.monotonic() - drain_started

        return {
            "pp_schedule": "one_f_one_b",
            "pipeline_fill_sec": fill_sec,
            "pipeline_steady_sec": steady_sec,
            "pipeline_drain_sec": drain_sec,
        }
