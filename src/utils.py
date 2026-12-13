import time
import random
import numpy as np
import torch

def set_seed(seed=42):
    """Ensure reproducibility across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(override_device=None):
    """Detect available accelerator (CUDA, MPS, or CPU)."""
    if override_device:
        device = torch.device(override_device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device


def sync_device(device):
    """Synchronize GPU queues for precise latency and throughput measurement."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def count_parameters(model):
    """Returns total parameter count in Millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def benchmark_inference_latency(model, device, input_size=1024, n_runs=25, warmup=5):
    """
    Measures per-call inference latency in milliseconds for one pre/post image pair at batch=1.
    Returns median, 25th percentile, 75th percentile, and pairs per second.
    """
    model.eval()
    dummy_pre = torch.randn(1, 3, input_size, input_size, device=device)
    dummy_post = torch.randn(1, 3, input_size, input_size, device=device)

    latencies = []
    with torch.no_grad():
        # Warmup passes
        for _ in range(warmup):
            _ = model(dummy_pre, dummy_post)
            sync_device(device)

        # Timed benchmark passes
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(dummy_pre, dummy_post)
            sync_device(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

    arr = np.array(latencies)
    median = float(np.median(arr))
    return {
        "median_ms": median,
        "p25_ms": float(np.percentile(arr, 25)),
        "p75_ms": float(np.percentile(arr, 75)),
        "n_runs": n_runs,
        "fps_pairs_per_sec": float(1000.0 / median) if median > 0 else 0.0
    }
