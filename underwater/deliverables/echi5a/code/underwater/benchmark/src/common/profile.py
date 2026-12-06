"""Model profiling with the same protocol for every architecture.

params (M), GFLOPs at 640x640 (Ultralytics' thop count for YOLO, torch FlopCounterMode otherwise; both
report 2 x MACs; 'gflops_flopcounter' uses FlopCounterMode on the GPU for EVERY model, attention included, for a
uniform comparison), weights size (MB), GPU latency at 640x640 batch 1 (FP16, 30 warm-up + 200 timed runs,
CUDA-synchronised, p50/p95 ms, FPS = 1000 / p50) and peak VRAM during the timed runs.
Latency is the bare network forward (no pre-processing, no NMS) so families are compared on equal terms;
the end-to-end numbers come from the Jetson benchmark (jetson/bench_jetson.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def size_mb(path):
    p = Path(path)
    return round(p.stat().st_size / 2**20, 3) if p and p.is_file() else None


def flops_torch(model, imgsz=640, device=None):
    """GFLOPs of one forward pass (torch.utils.flop_counter counts 2 x MACs for conv / matmul)."""
    from torch.utils.flop_counter import FlopCounterMode
    device = device or next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    x = torch.zeros(1, 3, imgsz, imgsz, device=device, dtype=dtype)
    was_training = model.training
    flags = [p.requires_grad for p in model.parameters()]
    model.eval()
    try:
        # grad mode stays on (FlopCounterMode's module tracker fails under no_grad / inference_mode on some
        # models, e.g. RF-DETR); frozen parameters mean no autograd graph is built
        for p in model.parameters():
            p.requires_grad_(False)
        with FlopCounterMode(display=False) as fc:
            model(x)
        return round(fc.get_total_flops() / 1e9, 3)
    except Exception as e:  # noqa: BLE001
        print(f"[profile] FLOP count failed: {type(e).__name__}: {e}")
        return None
    finally:
        for p, f in zip(model.parameters(), flags):
            p.requires_grad_(f)
        model.train(was_training)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latency(model, imgsz=640, warmup=30, runs=200, half=True, device=None, forward=None):
    """Time model(x) (or forward(x)) for a 1x3ximgszximgsz input. Falls back to autocast, then FP32, if the
    model refuses .half(). On CPU: FP32 and at most 20 runs (smoke tests only)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device).eval()
    forward = forward or model
    if device.type != "cuda":
        half, warmup, runs = False, min(warmup, 3), min(runs, 20)
    modes = ["half", "autocast", "fp32"] if half else ["fp32"]
    for mode in modes:
        try:
            m = model.half() if mode == "half" else model.float()
            x = torch.rand(1, 3, imgsz, imgsz, device=device, dtype=torch.float16 if mode == "half" else torch.float32)
            ctx = torch.autocast("cuda", dtype=torch.float16) if mode == "autocast" else torch.no_grad()
            times = []
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad(), ctx:
                for i in range(warmup + runs):
                    _sync(device)
                    t0 = time.perf_counter()
                    forward(x)
                    _sync(device)
                    if i >= warmup:
                        times.append((time.perf_counter() - t0) * 1000)
            t = np.array(times)
            peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
            m.float()
            return {"latency_p50_ms": round(float(np.percentile(t, 50)), 3),
                    "latency_p95_ms": round(float(np.percentile(t, 95)), 3),
                    "latency_mean_ms": round(float(t.mean()), 3),
                    "fps_gpu": round(1000.0 / float(np.percentile(t, 50)), 1),
                    "peak_vram_mb": round(peak, 1) if peak else None,
                    "latency_precision": mode if device.type == "cuda" else "fp32-cpu",
                    "latency_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                    "latency_protocol": f"bs1 {imgsz}x{imgsz}, {warmup} warm-up + {runs} runs, forward only"}
        except Exception as e:  # noqa: BLE001
            print(f"[profile] latency in {mode} failed: {type(e).__name__}: {str(e)[:200]}")
            model.float()
    return {}


def profile_ultralytics(weights, imgsz=640, warmup=30, runs=200):
    """params / GFLOPs from Ultralytics' own model.info(), latency of the fused nn.Module."""
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    y = YOLO(str(weights))
    net = y.model.fuse() if hasattr(y.model, "fuse") else y.model  # fused conv+bn, as Ultralytics reports it
    gflops = get_flops(net, imgsz)  # thop, 2 x MACs; same number as model.info()
    out = {"params_m": round(count_params(net) / 1e6, 3), "gflops": round(float(gflops), 3) if gflops else None,
           "gflops_source": "ultralytics (thop)", "size_mb": size_mb(weights)}
    if torch.cuda.is_available():
        net = net.cuda()
    out["gflops_flopcounter"] = flops_torch(net, imgsz)  # same counter as the other families (counts attention)
    out.update(latency(net, imgsz=imgsz, warmup=warmup, runs=runs))
    return out


def profile_torch(model, weights=None, imgsz=640, warmup=30, runs=200, forward=None):
    """Generic nn.Module (RF-DETR, D-FINE): params, FlopCounterMode GFLOPs, latency."""
    out = {"params_m": round(count_params(model) / 1e6, 3), "size_mb": size_mb(weights) if weights else None}
    if torch.cuda.is_available():
        model = model.cuda()
    out["gflops"] = out["gflops_flopcounter"] = flops_torch(model, imgsz)
    out["gflops_source"] = "torch FlopCounterMode"
    out.update(latency(model, imgsz=imgsz, warmup=warmup, runs=runs, forward=forward))
    return out
