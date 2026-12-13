"""
Fast Pipeline Verification Test.
Runs synthetic forward passes through all 3 backbones to verify dependencies,
tensor shapes, loss functions, and metrics before launching full training runs on UCloud.
Usage:
    python tests/test_pipeline.py
"""
import sys
from pathlib import Path
import torch

# Add repo root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import SiameseFPN
from src.loss import XBDLoss
from src.metrics import XBDMetrics, compute_ebpg
from src.explainability import generate_seg_gradcam
from src.utils import get_device, count_parameters

PARAM_RANGES = {
    "resnet50.a1_in1k": (34.0, 38.0),
    "convnext_tiny.fb_in1k": (38.0, 42.0),
    "swin_tiny_patch4_window7_224": (37.0, 42.0)
}

def test_backbone(backbone_name, device):
    print(f"\nTesting Backbone: {backbone_name} on {device}...")
    try:
        model = SiameseFPN(backbone_name=backbone_name, num_classes=5, pretrained=False).to(device)
        p_count = count_parameters(model)
        print(f"  [+] Initialized model: {p_count:.2f}M parameters")

        # 1. Assert correct multi-scale reductions [4, 8, 16, 32] (Fixes C1)
        reductions = model.encoder.feature_info.reduction()
        assert reductions == [4, 8, 16, 32], f"Wrong reductions {reductions} != [4, 8, 16, 32]"
        print(f"  [+] Reductions verified: {reductions}")

        # 2. Assert expected parameter ranges (Fixes C1)
        if backbone_name in PARAM_RANGES:
            min_p, max_p = PARAM_RANGES[backbone_name]
            assert min_p <= p_count <= max_p, f"Parameter count {p_count:.2f}M outside expected range [{min_p}, {max_p}]M"

        # 3. Test forward pass at real train crop size (512x512) and native tile size (1024x1024) (Fixes C5)
        for sz in (512, 1024):
            x_pre = torch.randn(1, 3, sz, sz, device=device)
            x_post = torch.randn(1, 3, sz, sz, device=device)
            with torch.no_grad():
                out = model(x_pre, x_post)
            assert out.shape == (1, 5, sz, sz), f"Unexpected shape {out.shape} at size {sz}"
        print(f"  [+] Multi-resolution forward passes OK: 512x512 and 1024x1024")

        # 4. Test loss & gradient backward pass
        dummy_pre = torch.randn(2, 3, 256, 256, device=device)
        dummy_post = torch.randn(2, 3, 256, 256, device=device)
        dummy_target = torch.randint(0, 5, (2, 256, 256), device=device)
        
        logits = model(dummy_pre, dummy_post)
        criterion = XBDLoss(ordinal_weight=0.5)
        loss = criterion(logits, dummy_target)
        assert not torch.isnan(loss), "Loss computed NaN"

        # Ignored (255) pixels must not crash the loss nor change it
        t_ign = dummy_target.clone(); t_ign[:, :8, :8] = 255
        l_ign = criterion(logits, t_ign)
        assert torch.isfinite(l_ign), "Loss with ignore_index pixels is not finite"
        loss.backward()
        print(f"  [+] Loss computation & backward OK: Loss value {loss.item():.4f}")

        # 5. Test metrics
        preds = logits.argmax(dim=1)
        metrics = XBDMetrics()
        metrics.update(preds, dummy_target)
        res = metrics.compute()
        assert "xview2_style_composite" in res, "Metrics dictionary missing composite score"
        print(f"  [+] Metrics computation OK: Composite {res['xview2_style_composite']:.4f}")

        # 6. Test Seg-Grad-CAM & EBPG calculation
        cam, _ = generate_seg_gradcam(model, dummy_pre[:1], dummy_post[:1])
        dummy_mask = (dummy_target[0] > 0).float()
        ebpg = compute_ebpg(cam, dummy_mask)
        print(f"  [+] Seg-Grad-CAM & EBPG OK: Cam shape {cam.shape}, Score {ebpg:.4f}")

        print(f"  --> PASSED: {backbone_name}")
        return True
    except Exception as e:
        print(f"  [!] FAILED: {backbone_name} with error:\n      {e}")
        return False


test_backbone.__test__ = False  # a helper taking arguments, not a pytest test itself


# pytest entry point (python -m pytest tests/): one test per backbone on the auto-detected device.
try:
    import pytest
except ImportError:  # pytest is optional when this file is run as a script
    pytest = None

if pytest is not None:
    @pytest.mark.parametrize("backbone", list(PARAM_RANGES))
    def test_pipeline_backbone(backbone):
        device = get_device()
        if device.type == "mps" and backbone.startswith("convnext"):
            # PyTorch MPS bug: ConvNeXt's full backward raises "view size is not compatible ..." on Apple GPUs
            # (passes on CPU and CUDA). Run this backbone on CPU so the check stays meaningful on a Mac.
            device = torch.device("cpu")
        assert test_backbone(backbone, device), f"pipeline check failed for {backbone} on {device}"


def main():
    print("=" * 60)
    print("  Running Pre-Flight Verification Tests for UCloud")
    print("=" * 60)
    device = get_device()
    print(f"Compute Device: {device}\n")

    backbones = [
        "resnet50.a1_in1k",
        "convnext_tiny.fb_in1k",
        "swin_tiny_patch4_window7_224"
    ]

    all_passed = True
    for b in backbones:
        passed = test_backbone(b, device)
        if not passed:
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("  ALL 3 BACKBONES VERIFIED SUCCESSFULLY!")
        print("  The codebase is ready for full training on UCloud.")
    else:
        print("  ERROR: One or more backbones failed. Halting before training.")
    print("=" * 60)
    return all_passed


if __name__ == "__main__":
    success = main()
    # Explicit non-zero exit code ensures run_ucloud.sh 'set -e' halts on failure (Fixes C5)
    sys.exit(0 if success else 1)
