"""Inference cost (Reviewer 1, comment 4).

Reports, per model and per inference mode (single pass, MC-T, ensemble-M):
parameters, latency per beat at batch 1 (streaming) and batch 512 (offline),
throughput, and peak accelerator memory, together with the hardware string.
Timings use warm-up iterations and torch.cuda.synchronize so GPU asynchrony
does not under-report latency.
"""
from __future__ import annotations

import os
import platform
import time
from typing import Callable, Dict, List

import numpy as np
import torch
import torch.nn as nn


def hardware_report() -> Dict[str, str]:
    cpu = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    ram_gb = "unknown"
    try:
        with open("/proc/meminfo") as f:
            kb = int(next(l for l in f if l.startswith("MemTotal")).split()[1])
            ram_gb = f"{kb / 1e6:.1f}"
    except (OSError, StopIteration):
        pass
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return {"cpu": cpu, "cpu_threads": str(os.cpu_count()), "ram_gb": ram_gb, "gpu": gpu,
            "torch": torch.__version__, "cuda": str(torch.version.cuda)}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def time_fn(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, device: torch.device,
            warmup: int = 10, reps: int = 50) -> Dict[str, float]:
    for _ in range(warmup):
        fn(x)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(x)
        _sync(device)
        t.append(time.perf_counter() - t0)
    t = np.asarray(t)
    n = x.shape[0]
    return {"batch": n, "ms_per_batch_median": float(np.median(t) * 1e3),
            "ms_per_beat": float(np.median(t) * 1e3 / n),
            "beats_per_s": float(n / np.median(t)),
            "peak_mem_mb": (float(torch.cuda.max_memory_allocated() / 1e6)
                            if device.type == "cuda" else float("nan"))}


def benchmark_model(name: str, model: nn.Module, device: torch.device, input_length: int = 187,
                    mc_samples: int = 20, ensemble_members: List[nn.Module] = None,
                    batches=(1, 512)) -> List[Dict]:
    model = model.to(device).eval()
    rows = []
    n_params = sum(p.numel() for p in model.parameters())
    modes = {"single_pass": lambda x: model(x),
             f"mc_{mc_samples}": lambda x: torch.stack([model(x, mc=True) for _ in range(mc_samples)]).mean(0)}
    if ensemble_members:
        mem = [m.to(device).eval() for m in ensemble_members]
        modes[f"ensemble_{len(mem)}"] = lambda x: torch.stack([m(x) for m in mem]).mean(0)
    for b in batches:
        x = torch.rand(b, input_length, device=device)
        for mode, fn in modes.items():
            r = time_fn(fn, x, device)
            r.update({"model": name, "mode": mode, "parameters": n_params,
                      "device": device.type})
            rows.append(r)
    return rows
