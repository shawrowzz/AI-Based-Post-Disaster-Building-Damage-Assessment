import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm

from .metrics import compute_ebpg, IGNORE_INDEX

DAMAGE_CMAP = ListedColormap(np.array([
    [0.00, 0.00, 0.00, 0.00],  # 0 background (transparent)
    [0.18, 0.80, 0.44, 0.90],  # 1 no damage (green)
    [0.95, 0.77, 0.06, 0.90],  # 2 minor (yellow)
    [0.90, 0.49, 0.13, 0.90],  # 3 major (orange)
    [0.91, 0.30, 0.24, 0.95],  # 4 destroyed (red)
]))
DAMAGE_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], DAMAGE_CMAP.N)

LEGEND_HANDLES = [
    mpatches.Patch(color="#2ecc71", label="1: No damage"),
    mpatches.Patch(color="#f1c40f", label="2: Minor damage"),
    mpatches.Patch(color="#e67e22", label="3: Major damage"),
    mpatches.Patch(color="#e74c3c", label="4: Destroyed"),
]


def denormalize_image(tensor):
    """Denormalize ImageNet-standardized RGB tensor [3, H, W] to [H, W, 3] in [0, 1]."""
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().numpy()
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    img = np.clip((tensor * std + mean).transpose(1, 2, 0), 0.0, 1.0)
    return img


def generate_seg_gradcam(model, pre_tensor, post_tensor, target_layer=None, target_classes=None):
    """
    Computes Seg-Grad-CAM on the specified intermediate layer (default: model.head[0]).
    target_classes: tuple/list of class indices to explain (default: (1, 2, 3, 4) all buildings; or (2, 3, 4) for damage-targeted CAM).
    """
    if target_layer is None:
        target_layer = model.head[0]
    if target_classes is None:
        target_classes = (1, 2, 3, 4)

    # The hook only stores the activation. The previous version also registered a tensor hook whose
    # closure referenced this dict, which itself held the tensor: a reference cycle through the C++
    # autograd graph that Python's GC cannot see, leaking the whole graph (~145 MB GPU per call).
    activations = {}
    def forward_hook(_mod, _inp, output):
        activations["act"] = output

    hook_handle = target_layer.register_forward_hook(forward_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = model(pre_tensor, post_tensor)
            pred = logits.argmax(dim=1)

            # Target mask over specified classes
            target_mask = torch.zeros_like(logits)
            for c in target_classes:
                target_mask[:, c] = (pred == c).float()

            # If model predicted none of target classes, explain their logits directly
            if target_mask.sum() == 0:
                for c in target_classes:
                    target_mask[:, c] = 1.0

            score = (logits * target_mask).sum()
            act = activations.pop("act")
            (grad,) = torch.autograd.grad(score, act)
    finally:
        hook_handle.remove()
        activations.clear()

    A = act[0].detach()   # [C, H_feat, W_feat]
    G = grad[0].detach()  # [C, H_feat, W_feat]
    del act, grad, logits, score, target_mask

    # Global average pooling over gradients to get channel weights
    weights = G.mean(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * A).sum(dim=0))
    cam = F.interpolate(cam[None, None], size=pre_tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).cpu().numpy()

    return cam, pred[0].cpu().numpy()


def save_attribution_figure(sample, pred, cam, ebpg, area_frac, output_path):
    """Saves a 5-panel visualization figure for publication and report documentation."""
    pre_rgb = denormalize_image(sample["pre"])
    post_rgb = denormalize_image(sample["post"])
    gt = sample["target"].numpy() if isinstance(sample["target"], torch.Tensor) else np.asarray(sample["target"])
    gt = np.where(gt == IGNORE_INDEX, 0, gt)  # don't render ignored pixels as damage

    fig, ax = plt.subplots(1, 5, figsize=(27, 6))

    ax[0].imshow(pre_rgb)
    ax[0].set_title("1. Pre-Disaster Optical", fontweight="bold", fontsize=12)

    ax[1].imshow(post_rgb)
    ax[1].set_title("2. Post-Disaster Optical", fontweight="bold", fontsize=12)

    ax[2].imshow(post_rgb)
    ax[2].imshow(gt, cmap=DAMAGE_CMAP, norm=DAMAGE_NORM)
    ax[2].set_title("3. Ground Truth Damage", fontweight="bold", fontsize=12)
    ax[2].legend(handles=LEGEND_HANDLES, loc="lower left", fontsize=9, framealpha=0.9, title="Damage Scale")

    ax[3].imshow(post_rgb)
    ax[3].imshow(pred, cmap=DAMAGE_CMAP, norm=DAMAGE_NORM)
    ax[3].set_title("4. Model Prediction", fontweight="bold", fontsize=12)

    ax[4].imshow(post_rgb)
    im = ax[4].imshow(cam, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    if (gt > 0).any():
        ax[4].contour(gt > 0, levels=[0.5], colors="white", linewidths=0.7)
    ax[4].set_title(
        f"5. Seg-Grad-CAM (Fused FPN)\nEBPG: {ebpg*100:.1f}% (Building Area: {area_frac*100:.1f}%)",
        fontweight="bold", fontsize=12
    )
    cb = fig.colorbar(im, ax=ax[4], fraction=0.046, pad=0.04)
    cb.set_label("Attribution Intensity", fontsize=10)

    for a in ax:
        a.axis("off")

    fig.suptitle(f"Sample: {sample.get('id', 'N/A')}  (White contours = Ground-truth building footprints)", fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def run_ebpg_study(model, val_dataset, device, n_tiles=50, target_layer=None, seed=42):
    """
    Evaluates attribution faithfulness (EBPG) across an event-stratified sample of tiles (Fixes H3).
    Ensures tiles are drawn equally across different disasters rather than only the first alphabetical event.
    """
    results = []
    layer = target_layer if target_layer is not None else model.head[0]

    # Stratify tiles across disaster events
    rng = np.random.default_rng(seed)
    by_event = {}
    for i in range(len(val_dataset)):
        ev = val_dataset.samples[i].get("event", "unknown")
        by_event.setdefault(ev, []).append(i)

    # Round-robin over events: take one accepted tile per event per round until n_tiles is reached,
    # so every event is represented before any event contributes a second tile.
    events = sorted(by_event.keys())
    queues = {ev: [int(i) for i in rng.permutation(by_event[ev])] for ev in events}

    def next_accepted(ev):
        """Pop candidates from an event's queue until one has enough building pixels."""
        while queues[ev]:
            i = queues[ev].pop(0)
            sample = val_dataset[i]
            gt = sample["target"].numpy() if isinstance(sample["target"], torch.Tensor) else np.asarray(sample["target"])
            buildings = (gt > 0) & (gt < IGNORE_INDEX)
            area_frac = float(buildings.mean())
            if area_frac >= 0.005:  # Skip tiles with virtually no buildings
                return i, sample, gt, buildings, area_frac
        return None

    selected = []
    while len(selected) < n_tiles and any(queues.values()):
        for ev in events:
            if len(selected) >= n_tiles:
                break
            hit = next_accepted(ev)
            if hit is not None:
                selected.append(hit)

    for i, sample, gt, buildings, area_frac in selected:
        pre = sample["pre"][None].to(device)
        post = sample["post"][None].to(device)

        cam, pred = generate_seg_gradcam(model, pre, post, target_layer=layer)
        score = compute_ebpg(cam, buildings)
        ratio = score / max(area_frac, 1e-6)

        results.append({
            "idx": i,
            "id": sample["id"],
            "event": sample.get("event", "unknown"),
            "ebpg": score,
            "building_area": area_frac,
            "ratio_above_chance": ratio,
            "damaged_pixels": int(((gt >= 2) & (gt < IGNORE_INDEX)).sum())
        })

    if not results:
        # Same keys as the non-empty case so callers never KeyError
        return {"n_tiles": 0, "mean_ebpg": 0.0, "mean_building_area": 0.0, "median_ratio": 1.0,
                "tiles_above_chance": 0, "per_tile": []}

    ebpg_vals = np.array([r["ebpg"] for r in results])
    area_vals = np.array([r["building_area"] for r in results])
    ratio_vals = np.array([r["ratio_above_chance"] for r in results])

    return {
        "n_tiles": len(results),
        "mean_ebpg": float(ebpg_vals.mean()),
        "mean_building_area": float(area_vals.mean()),
        "median_ratio": float(np.median(ratio_vals)),
        "tiles_above_chance": int((ratio_vals > 1.0).sum()),
        "per_tile": results
    }
