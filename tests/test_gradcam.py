"""
Seg-Grad-CAM regression tests.
  1. The autograd.grad implementation yields the same heatmap as the original backward()+tensor-hook
     version (max abs diff < 1e-6).
  2. Repeated calls do not grow accelerator memory (the original leaked ~145 MB per call on CUDA).
     Runs on CUDA (or Apple MPS); skipped on CPU.
Usage:
    python -m pytest tests/test_gradcam.py -v
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import SiameseFPN
from src.explainability import generate_seg_gradcam
from src.utils import get_device

BACKBONE = "resnet50.a1_in1k"


def _reference_gradcam(model, pre_tensor, post_tensor, target_classes=(1, 2, 3, 4)):
    """The original (leaking) implementation, kept verbatim as the numerical reference."""
    target_layer = model.head[0]
    activations = {}

    def forward_hook(_mod, _inp, output):
        activations["act"] = output
        output.register_hook(lambda grad: activations.__setitem__("grad", grad))

    hook_handle = target_layer.register_forward_hook(forward_hook)
    model.eval()
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        logits = model(pre_tensor, post_tensor)
        pred = logits.argmax(dim=1)
        target_mask = torch.zeros_like(logits)
        for c in target_classes:
            target_mask[:, c] = (pred == c).float()
        if target_mask.sum() == 0:
            for c in target_classes:
                target_mask[:, c] = 1.0
        score = (logits * target_mask).sum()
        score.backward()
    hook_handle.remove()

    A = activations["act"][0].detach()
    G = activations["grad"][0].detach()
    weights = G.mean(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * A).sum(dim=0))
    cam = F.interpolate(cam[None, None], size=pre_tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
    return cam, pred[0].cpu().numpy()


def _inputs(device, size=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    pre = torch.randn(1, 3, size, size, generator=g).to(device)
    post = torch.randn(1, 3, size, size, generator=g).to(device)
    return pre, post


def test_heatmap_matches_reference():
    torch.manual_seed(0)
    model = SiameseFPN(backbone_name=BACKBONE, num_classes=5, pretrained=False).eval()
    pre, post = _inputs("cpu")
    cam_ref, pred_ref = _reference_gradcam(model, pre, post)
    cam_new, pred_new = generate_seg_gradcam(model, pre, post)
    assert cam_new.shape == cam_ref.shape == (128, 128)
    assert np.array_equal(pred_new, pred_ref)
    max_diff = float(np.abs(cam_new - cam_ref).max())
    assert max_diff < 1e-6, f"heatmap differs from reference by {max_diff}"
    # Damage-only target classes go through the same code path
    cam_ref2, _ = _reference_gradcam(model, pre, post, target_classes=(2, 3, 4))
    cam_new2, _ = generate_seg_gradcam(model, pre, post, target_classes=(2, 3, 4))
    assert float(np.abs(cam_new2 - cam_ref2).max()) < 1e-6


def _accelerator():
    device = get_device()
    if device.type == "cuda":
        return device, torch.cuda.memory_allocated, torch.cuda.synchronize
    if device.type == "mps":
        return device, torch.mps.current_allocated_memory, torch.mps.synchronize
    return None, None, None


@pytest.mark.skipif(_accelerator()[0] is None, reason="needs a CUDA or MPS device")
def test_no_memory_growth_over_50_calls():
    device, allocated, sync = _accelerator()
    torch.manual_seed(0)
    model = SiameseFPN(backbone_name=BACKBONE, num_classes=5, pretrained=False).to(device).eval()
    pre, post = _inputs(device, size=256)

    # Warm-up: let the allocator and cuDNN/MPS caches settle before taking the baseline
    for _ in range(3):
        generate_seg_gradcam(model, pre, post)
    gc.collect()
    sync()
    baseline = allocated()

    for _ in range(50):
        generate_seg_gradcam(model, pre, post)
    gc.collect()
    sync()
    growth_mb = (allocated() - baseline) / 2**20
    # One leaked graph at 256x256 is tens of MB, so 50 leaks would be far above this tolerance.
    assert growth_mb < 8, f"allocated memory grew by {growth_mb:.1f} MB over 50 Grad-CAM calls"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
