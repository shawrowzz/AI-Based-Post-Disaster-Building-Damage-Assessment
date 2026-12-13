"""
Shared visualisation helpers for the API and the Streamlit app:
damage-mask colouring and overlays, the GT-vs-prediction error map, Grad-CAM heatmaps,
and (base64) PNG encoding. All functions take/return plain numpy arrays.
"""
import base64
import io

import numpy as np
from PIL import Image
from matplotlib import colormaps

from .metrics import IGNORE_INDEX

# Damage classes 1-4 (0 = background and 255 = ignore are never coloured)
DAMAGE_COLORS = {
    1: (46, 204, 113),   # No damage (green)
    2: (241, 196, 15),   # Minor damage (yellow)
    3: (230, 126, 34),   # Major damage (orange)
    4: (231, 76, 60),    # Destroyed (red)
}

DAMAGE_LABELS = {
    0: "Background",
    1: "No damage",
    2: "Minor damage",
    3: "Major damage",
    4: "Destroyed",
}

# Error-map categories (pixel-wise comparison of prediction against ground truth)
ERR_NONE, ERR_CORRECT, ERR_MISSED, ERR_FALSE, ERR_WRONG_CLASS = 0, 1, 2, 3, 4

ERROR_COLORS = {
    ERR_CORRECT: (0, 200, 0),        # building, correct damage class (green)
    ERR_MISSED: (30, 90, 255),       # GT building predicted as background (blue)
    ERR_FALSE: (255, 0, 255),        # GT background predicted as building (magenta)
    ERR_WRONG_CLASS: (255, 0, 0),    # building found, wrong damage class (red)
}

ERROR_LABELS = {
    ERR_CORRECT: "Correct building",
    ERR_MISSED: "Missed building",
    ERR_FALSE: "False building",
    ERR_WRONG_CLASS: "Wrong damage class",
}


def hex_color(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def sanitize_target(mask):
    """
    Turn a decoded label PNG into a class-id array, mirroring XBDDataset:
    RGB/RGBA masks use the first channel; values outside 0..4 become IGNORE_INDEX (255).
    """
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = mask.astype(np.int64)
    invalid = (mask < 0) | (mask > 4)
    return np.where(invalid, IGNORE_INDEX, mask).astype(np.uint8)


def colorize_mask(mask, alpha=1.0):
    """Class-id mask [H, W] -> RGBA uint8 [H, W, 4]; background and ignore pixels are transparent."""
    mask = np.asarray(mask)
    rgba = np.zeros(mask.shape + (4,), dtype=np.uint8)
    a = int(round(255 * float(alpha)))
    for c, color in DAMAGE_COLORS.items():
        idx = mask == c
        rgba[idx, :3] = color
        rgba[idx, 3] = a
    return rgba


def blend_rgba(rgb, rgba, alpha=1.0):
    """Alpha-composite an RGBA layer onto an RGB image; `alpha` scales the layer's own alpha."""
    base = np.asarray(rgb, dtype=np.float32)[..., :3]
    layer = np.asarray(rgba, dtype=np.float32)
    w = (layer[..., 3:4] / 255.0) * float(alpha)
    out = base * (1.0 - w) + layer[..., :3] * w
    return np.clip(out, 0, 255).round().astype(np.uint8)


def overlay_mask(rgb, mask, alpha=0.55):
    """Damage colours (classes 1-4) blended onto an RGB image at the given opacity."""
    return blend_rgba(rgb, colorize_mask(mask), alpha)


def error_categories(pred, target):
    """
    Per-pixel error category (ERR_* constants) of prediction vs ground truth.
    Ignore pixels (255) and pixels that are background in both are ERR_NONE.
    """
    pred = np.asarray(pred)
    target = np.asarray(target)
    if pred.shape != target.shape:
        raise ValueError(f"prediction {pred.shape} and target {target.shape} differ in shape")
    valid = target != IGNORE_INDEX
    gt_bld = valid & (target >= 1) & (target <= 4)
    pr_bld = (pred >= 1) & (pred <= 4)

    cat = np.full(target.shape, ERR_NONE, dtype=np.uint8)
    cat[gt_bld & pr_bld & (pred == target)] = ERR_CORRECT
    cat[gt_bld & pr_bld & (pred != target)] = ERR_WRONG_CLASS
    cat[gt_bld & ~pr_bld] = ERR_MISSED
    cat[valid & (target == 0) & pr_bld] = ERR_FALSE
    return cat


def error_map(pred, target, alpha=1.0):
    """
    RGBA error map: correct building = green, missed building = blue, false building = magenta,
    wrong damage class = red; background and ignore pixels are fully transparent.
    Returns (rgba [H, W, 4] uint8, counts {label: pixel count}).
    """
    cat = error_categories(pred, target)
    rgba = np.zeros(cat.shape + (4,), dtype=np.uint8)
    a = int(round(255 * float(alpha)))
    counts = {}
    for k, color in ERROR_COLORS.items():
        idx = cat == k
        rgba[idx, :3] = color
        rgba[idx, 3] = a
        counts[ERROR_LABELS[k]] = int(idx.sum())
    return rgba, counts


def heatmap_rgb(cam, cmap="jet"):
    """Normalised CAM [H, W] in [0, 1] -> RGB uint8 using a matplotlib colormap."""
    cam = np.clip(np.asarray(cam, dtype=np.float32), 0.0, 1.0)
    return (colormaps[cmap](cam)[..., :3] * 255).round().astype(np.uint8)


def overlay_heatmap(rgb, cam, alpha=0.5, cmap="jet"):
    """Grad-CAM heatmap blended onto an RGB image."""
    heat = heatmap_rgb(cam, cmap)
    base = np.asarray(rgb, dtype=np.float32)[..., :3]
    out = base * (1.0 - alpha) + heat.astype(np.float32) * alpha
    return np.clip(out, 0, 255).round().astype(np.uint8)


def png_bytes(array):
    """uint8 array (H x W class ids / grey, H x W x 3 RGB or H x W x 4 RGBA) -> lossless PNG bytes."""
    array = np.asarray(array)
    if array.dtype != np.uint8:
        raise ValueError(f"expected uint8 array, got {array.dtype}")
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


def encode_png_b64(array):
    """uint8 array -> base64-encoded PNG string (no data-URI prefix)."""
    return base64.b64encode(png_bytes(array)).decode("ascii")


def decode_png_b64(data):
    """base64 PNG string (optionally a data URI) -> numpy array."""
    if data.startswith("data:"):
        data = data.split(",", 1)[1]
    return np.array(Image.open(io.BytesIO(base64.b64decode(data))))
