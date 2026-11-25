"""One-shot torch.profiler window inside a long training run."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import pytorch_lightning as pl
import torch
from torch.profiler import ProfilerActivity, profile, schedule


class StepProfiler(pl.Callback):
    """Profile ``active`` training steps on every rank, ``skip`` steps after fit start.

    Steps are counted from the start of this process, so compilation and warmup
    after a resume can be skipped. Each rank writes a gzipped Chrome trace and a
    text table of the top operators to ``directory``; the profiler is then torn
    down and the rest of training runs unprofiled.
    """

    def __init__(self, directory: str, skip: int = 300, warmup: int = 3, active: int = 10):
        if skip < 0 or warmup < 0 or active <= 0:
            raise ValueError("profile skip/warmup must be >= 0 and active > 0")
        self.directory = Path(directory)
        self.skip, self.warmup, self.active = skip, warmup, active
        self._profiler = None
        self._seen = 0
        self._done = False

    def _export(self, profiler) -> None:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.directory.mkdir(parents=True, exist_ok=True)
        profiler.export_chrome_trace(str(self.directory / f"rank{rank}.trace.json.gz"))
        averages = profiler.key_averages()
        lines = []
        for sort_by in ("self_cuda_time_total", "self_cpu_time_total"):
            lines.append(f"=== rank {rank}, {self.active} steps, sorted by {sort_by} ===")
            lines.append(averages.table(sort_by=sort_by, row_limit=40))
        (self.directory / f"rank{rank}.table.txt").write_text("\n".join(lines))

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self._done or self._profiler is not None or self._seen < self.skip:
            return
        self._profiler = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=0, warmup=self.warmup, active=self.active, repeat=1),
            on_trace_ready=self._export,
        )
        self._profiler.__enter__()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._seen += 1
        if self._profiler is None:
            return
        self._profiler.step()
        if self._profiler.step_num >= self.warmup + self.active:
            self._profiler.__exit__(None, None, None)
            self._profiler = None
            self._done = True


class StepTimer(pl.Callback):
    """Benchmark helper: wall-clock time of ``steps`` training steps after ``skip``.

    Rank 0 writes a JSON summary to ``path`` and the trainer stops, so a
    benchmark job can run many short configurations back to back.
    """

    def __init__(self, path: str, skip: int = 100, steps: int = 200, label: str = ""):
        if skip < 0 or steps <= 1:
            raise ValueError("step_timer skip must be >= 0 and steps > 1")
        self.path = Path(path)
        self.skip, self.steps, self.label = skip, steps, label
        self._seen = 0
        self._times: list[float] = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._seen += 1
        if self._seen == self.skip + 1 and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if self._seen <= self.skip:
            return
        # Synchronize only at the window edges: the mean is exact and keeps the CPU
        # run-ahead that real training relies on; per-step deltas are CPU-side.
        first, last = len(self._times) == 0, len(self._times) == self.steps - 1
        if (first or last) and torch.cuda.is_available():
            torch.cuda.synchronize()
        self._times.append(perf_counter())
        if len(self._times) < self.steps:
            return
        if trainer.is_global_zero:
            import json
            import statistics
            deltas = sorted(b - a for a, b in zip(self._times, self._times[1:]))
            world = trainer.world_size
            batch_size = int(batch["ab"].shape[0])
            median = statistics.median(deltas)
            summary = {
                "label": self.label, "world_size": world, "batch_size_per_gpu": batch_size,
                "global_batch": batch_size * world, "timed_steps": len(deltas),
                "ms_per_step_mean": 1000 * (self._times[-1] - self._times[0]) / len(deltas),
                "ms_per_step_median_cpu_side": 1000 * median,
                "ms_per_step_p90_cpu_side": 1000 * deltas[int(0.9 * (len(deltas) - 1))],
                "images_per_sec": batch_size * world * len(deltas) / (self._times[-1] - self._times[0]),
                "peak_memory_gib_rank0": (torch.cuda.max_memory_allocated() / 2**30
                                          if torch.cuda.is_available() else None),
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(summary, indent=2))
        trainer.should_stop = True
