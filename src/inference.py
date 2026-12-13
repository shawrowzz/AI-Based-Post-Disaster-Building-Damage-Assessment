"""
Shared inference helpers for the API (app/api.py) and the Streamlit app (app/app.py):
checkpoint resolution, model loading, ImageNet preprocessing (same as src/dataset.py),
prediction, per-tile scoring with XBDMetrics, and the model card table.
"""
import os
from pathlib import Path

import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

from .model import SiameseFPN
from .metrics import XBDMetrics, CLASS_NAMES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_BACKBONE = "convnext_tiny.fb_in1k"

# Model cards. Stage 1 = held-out 10% test tiles of the xBD *train* release (tier1, 80/10/10 per disaster),
# mean of seeds 42/43/44. Stage 2 = official xBD test set after training on tier1 + tier3 (mean ± std over
# the same seeds, 30 epochs); the checkpoints in xbd_models_e30/ are these Stage 2 models. Pixel-level xView2-style scores:
# composite = 0.3 * localization F1 + 0.7 * harmonic damage F1. Latency: one 1024x1024 pair, batch 1.
MODEL_CARDS = {
    "convnext_tiny.fb_in1k": {
        "label": "ConvNeXt-Tiny",
        "stage1_composite": 0.767,
        "stage2_composite": 0.774,
        "stage2_composite_std": 0.006,
        "latency_ms_1024": 118,
    },
    "swin_tiny_patch4_window7_224": {
        "label": "Swin-Tiny",
        "stage1_composite": 0.762,
        "stage2_composite": 0.763,
        "stage2_composite_std": 0.006,
        "latency_ms_1024": 139,
    },
    "resnet50.a1_in1k": {
        "label": "ResNet-50",
        "stage1_composite": 0.704,
        "stage2_composite": 0.716,
        "stage2_composite_std": 0.038,
        "latency_ms_1024": 46,
    },
}

SCORES_NOTE = (
    "Scores are pixel-level (xView2-style composite = 0.3 x localization F1 + 0.7 x harmonic damage F1). "
    "Stage 1 numbers come from a held-out 10% split of the xBD train release, not the official test set; "
    "Stage 2 numbers (30 epochs) are on the official xBD test set. Latency is per 1024x1024 pre/post pair on a "
    "NVIDIA B200 MIG 1g.23gb slice."
)


def resolve_checkpoint_dir(repo_root):
    """CHECKPOINT_DIR from the environment (relative paths are relative to the repo root)."""
    repo_root = Path(repo_root)
    ckpt_env = os.getenv("CHECKPOINT_DIR")
    if ckpt_env:
        path = Path(ckpt_env) if os.path.isabs(ckpt_env) else repo_root / ckpt_env
    else:
        path = repo_root / os.getenv("OUTPUT_DIR", "outputs") / "checkpoints"
    return path.resolve()


def checkpoint_name(backbone):
    """Default checkpoint file name written by train.py, e.g. best_convnext_tiny_fb_in1k.pth."""
    return f"best_{backbone.replace('.', '_').replace('/', '_')}.pth"


def available_backbones(checkpoint_dir):
    """Backbones (in MODEL_CARDS order) whose default checkpoint exists in checkpoint_dir."""
    checkpoint_dir = Path(checkpoint_dir)
    return [b for b in MODEL_CARDS if (checkpoint_dir / checkpoint_name(b)).is_file()]


def load_model(backbone, ckpt_path, device):
    """Build SiameseFPN and load weights (either a {'state_dict': ...} checkpoint or a raw state dict)."""
    model = SiameseFPN(backbone_name=backbone, num_classes=5, pretrained=False).to(device)
    state = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        ckpt_backbone = state.get("backbone")
        if ckpt_backbone and ckpt_backbone != backbone:
            raise ValueError(f"checkpoint was trained with backbone '{ckpt_backbone}', not '{backbone}'")
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


_TRANSFORM = A.Compose([
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
], additional_targets={"image_post": "image"})


def to_tensors(pre_rgb, post_rgb, device):
    """uint8 RGB arrays [H, W, 3] -> ImageNet-normalised tensors [1, 3, H, W] on device."""
    aug = _TRANSFORM(image=np.asarray(pre_rgb), image_post=np.asarray(post_rgb))
    return aug["image"].unsqueeze(0).to(device), aug["image_post"].unsqueeze(0).to(device)


@torch.no_grad()
def predict_mask(model, pre_tensor, post_tensor):
    """Argmax class-id mask [H, W] (uint8, values 0..4)."""
    logits = model(pre_tensor, post_tensor)
    return logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)


def damage_summary(pred_mask):
    """Pixel counts per class, building pixel count and share of building pixels per damage class."""
    pred_mask = np.asarray(pred_mask)
    counts = {CLASS_NAMES[c]: int((pred_mask == c).sum()) for c in range(5)}
    building = sum(counts[CLASS_NAMES[c]] for c in range(1, 5))
    distribution = {}
    if building > 0:
        distribution = {CLASS_NAMES[c]: counts[CLASS_NAMES[c]] / building for c in range(1, 5)}
    return {
        "building_pixel_count": building,
        "building_coverage_percent": 100.0 * building / max(pred_mask.size, 1),
        "damage_distribution": distribution,
        "raw_counts": counts,
    }


def tile_metrics(pred_mask, target_mask):
    """xView2-style scores for one tile via XBDMetrics (ignore pixels, value 255, are excluded)."""
    metrics = XBDMetrics(num_classes=5)
    metrics.update(np.asarray(pred_mask), np.asarray(target_mask))
    return metrics.compute()
