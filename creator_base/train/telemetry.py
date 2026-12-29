"""Lightweight Training Infra Telemetry: GradNorm, Data-Wait vs Compute, Throughput & MFU.

Designed for T4 / L4 / A100 Colab and workstation training loops with near-zero CPU/GPU overhead:
  - Tracks per-step and rolling-window `data_wait_ms` vs `compute_ms` (`data_wait_ratio`)
  - Tracks pre-clip `grad_norm` (L2 norm over trainable parameters)
  - Tracks `samples_per_sec` and `steps_per_sec`
  - Estimates achieved TFLOP/s and Model FLOPs Utilization (MFU) against standard GPU peak specs
  - Reports `peak_vram_mb` on CUDA devices
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import torch
import torch.nn as nn


# Dense BF16/FP16 Tensor Core peak TFLOP/s (non-sparse) for common training GPUs.
_GPU_PEAK_TFLOPS: tuple[tuple[str, float], ...] = (
    ("h100", 989.0),
    ("a100", 312.0),
    ("l40s", 362.0),
    ("l40", 181.0),
    ("rtx 4090", 165.0),
    ("rtx 3090", 142.0),
    ("l4", 121.0),
    ("a10g", 125.0),
    ("a10", 125.0),
    ("v100", 125.0),
    ("t4", 65.0),
)


def detect_gpu_peak_tflops(device: torch.device | str) -> float | None:
    """Return dense FP16/BF16 Tensor Core peak TFLOP/s for known CUDA GPUs, or None on CPU/unknown."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    name = torch.cuda.get_device_name(dev).lower()
    for key, peak in _GPU_PEAK_TFLOPS:
        if key in name:
            return peak
    return None


def compute_grad_norm(model: nn.Module) -> float:
    """Compute exact L2 gradient norm across all trainable parameters with active gradients."""
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach()
            total_sq += float(torch.sum(g.float() * g.float()).item())
    return float(total_sq ** 0.5)


def estimate_step_flops(
    active_params: int,
    batch_size: int,
    seq_len: int,
    num_loops: int = 2,
    *,
    include_backward: bool = True,
) -> float:
    """Approximate dense MatMul FLOPs for one recurrent Transformer training step.

    Uses standard 6 * N_eff * tokens (2*N forward + 4*N backward) scaled by recurrence depth.
    Note: Recurrent Core (4/8 layers) runs `num_loops` times; effective parameter multiplier
    is `(0.5 + 0.5 * num_loops)`.
    """
    mult = 6.0 if include_backward else 2.0
    loop_scale = 0.5 + 0.5 * max(1, int(num_loops))
    return float(mult * active_params * loop_scale * max(1, int(batch_size)) * max(1, int(seq_len)))


@dataclass
class StepPerfRecord:
    data_wait_ms: float
    compute_ms: float
    step_ms: float
    batch_size: int
    grad_norm: float | None
    est_tflops: float
    est_mfu: float | None
    peak_vram_mb: float | None


class TrainingPerfMonitor:
    """Rolling-window training profiler for T4 / L4 / A100 throughput, data wait, GradNorm & MFU."""

    def __init__(
        self,
        *,
        active_params: int,
        device: torch.device | str = "cpu",
        window_size: int = 50,
        gpu_peak_tflops: float | None = None,
    ) -> None:
        self.active_params = int(active_params)
        self.device = torch.device(device)
        self.gpu_peak_tflops = (
            float(gpu_peak_tflops)
            if gpu_peak_tflops is not None
            else detect_gpu_peak_tflops(self.device)
        )
        self._records: deque[StepPerfRecord] = deque(maxlen=max(1, int(window_size)))
        self._t_last_step_end: float | None = None
        self._t_compute_start: float | None = None
        self._total_steps = 0
        self._total_samples = 0

    def start_epoch(self) -> None:
        now = perf_counter()
        self._t_last_step_end = now
        self._t_compute_start = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def mark_data_ready(self) -> float:
        """Call immediately after `batch = next(loader)` returns; returns `data_wait_ms`."""
        now = perf_counter()
        wait_ms = 0.0 if self._t_last_step_end is None else (now - self._t_last_step_end) * 1000.0
        self._t_compute_start = now
        self._last_data_wait_ms = wait_ms
        return wait_ms

    def mark_step_end(
        self,
        *,
        batch_size: int,
        seq_len: int = 176,
        num_loops: int = 2,
        grad_norm: float | None = None,
        sync_cuda: bool = False,
    ) -> StepPerfRecord:
        """Call immediately after optimizer step; records compute latency, throughput, GradNorm & MFU."""
        if sync_cuda and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        now = perf_counter()
        data_wait_ms = float(getattr(self, "_last_data_wait_ms", 0.0))
        compute_ms = (
            0.0 if self._t_compute_start is None else max(1e-6, (now - self._t_compute_start) * 1000.0)
        )
        step_ms = data_wait_ms + compute_ms
        flops = estimate_step_flops(self.active_params, batch_size, seq_len, num_loops=num_loops)
        est_tflops = flops / max(step_ms * 1e-3, 1e-9) / 1e12
        est_mfu = (est_tflops / self.gpu_peak_tflops) if (self.gpu_peak_tflops and self.gpu_peak_tflops > 0) else None
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)
            if (self.device.type == "cuda" and torch.cuda.is_available())
            else None
        )
        rec = StepPerfRecord(
            data_wait_ms=data_wait_ms,
            compute_ms=compute_ms,
            step_ms=step_ms,
            batch_size=int(batch_size),
            grad_norm=float(grad_norm) if grad_norm is not None else None,
            est_tflops=est_tflops,
            est_mfu=est_mfu,
            peak_vram_mb=peak_vram_mb,
        )
        self._records.append(rec)
        self._total_steps += 1
        self._total_samples += int(batch_size)
        self._t_last_step_end = now
        self._t_compute_start = None
        return rec

    def summary(self) -> dict[str, Any]:
        """Return rolling-window training infra metrics suitable for JSONL logging."""
        if not self._records:
            return {"steps": 0}
        n = len(self._records)
        mean_wait = sum(r.data_wait_ms for r in self._records) / n
        mean_comp = sum(r.compute_ms for r in self._records) / n
        mean_step = sum(r.step_ms for r in self._records) / n
        tot_samples = sum(r.batch_size for r in self._records)
        tot_sec = sum(r.step_ms for r in self._records) / 1000.0
        gnorms = [r.grad_norm for r in self._records if r.grad_norm is not None]
        mfus = [r.est_mfu for r in self._records if r.est_mfu is not None]
        vrams = [r.peak_vram_mb for r in self._records if r.peak_vram_mb is not None]
        out: dict[str, Any] = {
            "steps": self._total_steps,
            "data_wait_ms": round(mean_wait, 2),
            "compute_ms": round(mean_comp, 2),
            "step_ms": round(mean_step, 2),
            "data_wait_ratio": round(mean_wait / max(mean_step, 1e-6), 4),
            "steps_per_sec": round(n / max(tot_sec, 1e-9), 3),
            "samples_per_sec": round(tot_samples / max(tot_sec, 1e-9), 2),
            "est_tflops": round(sum(r.est_tflops for r in self._records) / n, 3),
        }
        if gnorms:
            out["grad_norm_mean"] = round(sum(gnorms) / len(gnorms), 4)
            out["grad_norm_max"] = round(max(gnorms), 4)
        if mfus:
            out["est_mfu"] = round(sum(mfus) / len(mfus), 4)
        if vrams:
            out["peak_vram_mb"] = round(max(vrams), 1)
        return out
