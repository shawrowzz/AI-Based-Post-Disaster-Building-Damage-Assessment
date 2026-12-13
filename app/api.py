"""
FastAPI Backend for Disaster Building Damage Assessment.
Usage:
    uvicorn app.api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health    service status
    GET  /models    backbones with an available checkpoint + their benchmark scores
    POST /predict   pre + post image -> damage statistics (optionally mask + overlay PNGs)
    POST /evaluate  pre + post + ground-truth mask -> prediction, overlays, error map, per-tile metrics
    POST /gradcam   pre + post image -> Seg-Grad-CAM heatmap for the post image
    POST /export/geojson  pre + post + xBD label JSON -> per-building damage candidates as GeoJSON
                          (for OSM / HOT review in JOSM or MapRoulette; not for direct upload to OSM)
Images are returned as base64-encoded PNG strings.
"""
import io
import os
import sys
import threading
from pathlib import Path
from PIL import Image
import numpy as np
from fastapi import FastAPI, File, UploadFile, Query, HTTPException
from fastapi.responses import JSONResponse

# Add parent directory to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config  # noqa: F401  (loads .env so CHECKPOINT_DIR / DEVICE are honoured)
from src.utils import get_device
from src.metrics import IGNORE_INDEX
from src.explainability import generate_seg_gradcam
from src import inference
from src import osm_export
from src import visualize as viz

app = FastAPI(
    title="Disaster Damage Assessment API",
    description="Siamese-FPN Satellite Building Localization & Damage Classification Service",
    version="1.1.0"
)

DEVICE = get_device(os.getenv("DEVICE", "").strip() or None)
LOADED_MODELS = {}
MAX_CACHED_MODELS = 3
INFERENCE_LOCK = threading.Lock()  # one forward pass at a time on the shared GPU

_REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = inference.resolve_checkpoint_dir(_REPO_ROOT)

# Input limits: xBD tiles are 1024x1024; reject anything that could exhaust GPU memory
MAX_SIDE = int(os.getenv("API_MAX_IMAGE_SIDE", "2048"))
MIN_SIDE = 64
Image.MAX_IMAGE_PIXELS = MAX_SIDE * MAX_SIDE * 4  # decompression-bomb guard

ALLOWED_BACKBONES = set(inference.MODEL_CARDS)
DEFAULT_BACKBONE = inference.DEFAULT_BACKBONE
OVERLAY_ALPHA = 0.55

BACKBONE_QUERY = Query(DEFAULT_BACKBONE, description=f"Backbone model, one of {sorted(ALLOWED_BACKBONES)}")
CHECKPOINT_QUERY = Query(None, description="Optional checkpoint file name inside CHECKPOINT_DIR "
                                           "(e.g. best_convnext_tiny_fb_in1k.pth)")


def get_model(backbone=DEFAULT_BACKBONE, checkpoint_name=None):
    if backbone not in ALLOWED_BACKBONES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported backbone: '{backbone}'. Allowed backbones: {sorted(ALLOWED_BACKBONES)}"
        )

    # Checkpoints may only be loaded from CHECKPOINT_DIR, referenced by file name (no arbitrary server paths)
    if checkpoint_name:
        if os.path.basename(checkpoint_name) != checkpoint_name or not checkpoint_name.endswith(".pth"):
            raise HTTPException(status_code=400,
                                detail="'checkpoint' must be a plain .pth file name inside the checkpoint directory.")
    else:
        checkpoint_name = inference.checkpoint_name(backbone)

    resolved_ckpt = (CHECKPOINT_DIR / checkpoint_name).resolve()
    if resolved_ckpt.parent != CHECKPOINT_DIR or not resolved_ckpt.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"No trained checkpoint '{checkpoint_name}' available for backbone '{backbone}'. "
                   f"Train the model first or point CHECKPOINT_DIR at a folder containing it."
        )
    resolved_ckpt = str(resolved_ckpt)

    cache_key = (backbone, resolved_ckpt)
    if cache_key not in LOADED_MODELS:
        if len(LOADED_MODELS) >= MAX_CACHED_MODELS:  # bounded cache: evict oldest
            LOADED_MODELS.pop(next(iter(LOADED_MODELS)))
        try:
            LOADED_MODELS[cache_key] = inference.load_model(backbone, resolved_ckpt, DEVICE)
        except Exception as e:
            raise HTTPException(status_code=503,
                                detail=f"Checkpoint '{checkpoint_name}' could not be loaded for backbone "
                                       f"'{backbone}': {e}")

    return LOADED_MODELS[cache_key]


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "allowed_backbones": sorted(ALLOWED_BACKBONES),
        "loaded_models": [f"{b} ({os.path.basename(c)})" for (b, c) in LOADED_MODELS.keys()]
    }


@app.get("/models")
def list_models():
    available = inference.available_backbones(CHECKPOINT_DIR)
    return {
        "default_backbone": DEFAULT_BACKBONE,
        "models": [
            {"backbone": b, "checkpoint": inference.checkpoint_name(b), "default": b == DEFAULT_BACKBONE,
             **inference.MODEL_CARDS[b]}
            for b in available
        ],
        "unavailable": [b for b in inference.MODEL_CARDS if b not in available],
        "scores_note": inference.SCORES_NOTE,
    }


def _load_upload(upload: UploadFile, label: str) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(upload.file.read()))
        img.load()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid {label} image upload: {e}")
    w, h = img.size
    if not (MIN_SIDE <= w <= MAX_SIDE and MIN_SIDE <= h <= MAX_SIDE):
        raise HTTPException(status_code=413 if max(w, h) > MAX_SIDE else 400,
                            detail=f"{label} image is {w}x{h}; each side must be within [{MIN_SIDE}, {MAX_SIDE}] px.")
    return img


def _load_pair(pre_file: UploadFile, post_file: UploadFile):
    pre_img = _load_upload(pre_file, "pre-disaster")
    post_img = _load_upload(post_file, "post-disaster")
    if pre_img.size != post_img.size:
        raise HTTPException(status_code=400,
                            detail=f"Pre ({pre_img.width}x{pre_img.height}) and post ({post_img.width}x{post_img.height}) "
                                   f"images must have identical dimensions (co-registered pair).")
    return np.array(pre_img.convert("RGB")), np.array(post_img.convert("RGB"))


def _run_model(fn, backbone, checkpoint, pre_np, post_np):
    """Run fn(model, pre_tensor, post_tensor) under the inference lock; OOM becomes a 503."""
    with INFERENCE_LOCK:
        model = get_model(backbone, checkpoint)
        pre_tensor, post_tensor = inference.to_tensors(pre_np, post_np, DEVICE)
        try:
            return fn(model, pre_tensor, post_tensor)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            raise HTTPException(status_code=503, detail="The model ran out of memory on this input; "
                                                        "try a smaller image or retry later.")


# Plain `def` (not async): FastAPI runs it in a worker thread, so blocking GPU inference
# does not stall the event loop.
@app.post("/predict")
def predict_damage(
    pre_file: UploadFile = File(...),
    post_file: UploadFile = File(...),
    backbone: str = BACKBONE_QUERY,
    checkpoint: str = CHECKPOINT_QUERY,
    return_mask: bool = Query(False, description="Also return the predicted class-id mask and a colour "
                                                 "overlay on the post image as base64 PNG")
):
    pre_np, post_np = _load_pair(pre_file, post_file)
    pred_mask = _run_model(inference.predict_mask, backbone, checkpoint, pre_np, post_np)

    response = {
        "backbone": backbone,
        "image_size": [int(pre_np.shape[1]), int(pre_np.shape[0])],
        **inference.damage_summary(pred_mask),
    }
    if return_mask:
        response["mask_png"] = viz.encode_png_b64(pred_mask)  # single channel, pixel value = class id 0..4
        response["overlay_png"] = viz.encode_png_b64(viz.overlay_mask(post_np, pred_mask, OVERLAY_ALPHA))
    return JSONResponse(response)


@app.post("/evaluate")
def evaluate_tile(
    pre_file: UploadFile = File(...),
    post_file: UploadFile = File(...),
    target_file: UploadFile = File(..., description="Ground-truth mask PNG, pixel values 0-4 (255 = ignore)"),
    backbone: str = BACKBONE_QUERY,
    checkpoint: str = CHECKPOINT_QUERY,
):
    pre_np, post_np = _load_pair(pre_file, post_file)
    target = viz.sanitize_target(np.array(_load_upload(target_file, "ground-truth mask")))
    if target.shape != pre_np.shape[:2]:
        raise HTTPException(status_code=400,
                            detail=f"Ground-truth mask ({target.shape[1]}x{target.shape[0]}) must have the same "
                                   f"size as the images ({pre_np.shape[1]}x{pre_np.shape[0]}).")
    ignored = int((target == IGNORE_INDEX).sum())
    if ignored == target.size:
        raise HTTPException(status_code=400,
                            detail="Ground-truth mask has no pixels with class values 0-4. Upload the xBD "
                                   "'*_target.png' label mask (class ids), not a colour visualisation.")

    pred_mask = _run_model(inference.predict_mask, backbone, checkpoint, pre_np, post_np)
    metrics = inference.tile_metrics(pred_mask, target)
    err_rgba, err_counts = viz.error_map(pred_mask, target)

    return JSONResponse({
        "backbone": backbone,
        "image_size": [int(pre_np.shape[1]), int(pre_np.shape[0])],
        "ignored_pixel_count": ignored,
        "metrics": metrics,  # XBDMetrics.compute(): F1s, composite, per-class F1, 5x5 confusion matrix (rows = GT)
        "error_counts": err_counts,
        "prediction": inference.damage_summary(pred_mask),
        "mask_png": viz.encode_png_b64(pred_mask),
        "prediction_overlay_png": viz.encode_png_b64(viz.overlay_mask(post_np, pred_mask, OVERLAY_ALPHA)),
        "ground_truth_overlay_png": viz.encode_png_b64(viz.overlay_mask(post_np, target, OVERLAY_ALPHA)),
        "error_map_png": viz.encode_png_b64(err_rgba),  # RGBA, background/ignore transparent
    })


@app.post("/gradcam")
def gradcam(
    pre_file: UploadFile = File(...),
    post_file: UploadFile = File(...),
    backbone: str = BACKBONE_QUERY,
    checkpoint: str = CHECKPOINT_QUERY,
):
    pre_np, post_np = _load_pair(pre_file, post_file)
    cam, _ = _run_model(generate_seg_gradcam, backbone, checkpoint, pre_np, post_np)
    return JSONResponse({
        "backbone": backbone,
        "image_size": [int(pre_np.shape[1]), int(pre_np.shape[0])],
        "target_layer": "head[0] (fused FPN features)",
        "heatmap_png": viz.encode_png_b64(viz.overlay_heatmap(post_np, cam)),  # jet heatmap over the post image
        "cam_png": viz.encode_png_b64((cam * 255).round().astype(np.uint8)),  # raw 8-bit attribution, 0..255
    })


MAX_LABEL_BYTES = 20 * 1024 * 1024


@app.post("/export/geojson")
def export_geojson(
    pre_file: UploadFile = File(...),
    post_file: UploadFile = File(...),
    label_file: UploadFile = File(..., description="xBD label file (*_post_disaster.json) with building "
                                                   "footprints in pixel and lng/lat coordinates"),
    backbone: str = BACKBONE_QUERY,
    checkpoint: str = CHECKPOINT_QUERY,
    include: str = Query(",".join(osm_export.DEFAULT_EXPORT),
                         description=f"Comma-separated predicted classes to export, from {osm_export.EXPORTABLE}"),
):
    """Per-building damage candidates as RFC 7946 GeoJSON. AI output for human review: do not upload to OSM as-is."""
    classes = [c.strip() for c in include.split(",") if c.strip()]
    unknown = [c for c in classes if c not in osm_export.EXPORTABLE]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown classes {unknown}; choose from {osm_export.EXPORTABLE}.")
    label_bytes = label_file.file.read(MAX_LABEL_BYTES + 1)
    if len(label_bytes) > MAX_LABEL_BYTES:
        raise HTTPException(status_code=413, detail="Label file is larger than 20 MB.")
    try:
        buildings, meta = osm_export.load_xbd_buildings(label_bytes)
    except ValueError as e:  # includes json.JSONDecodeError
        raise HTTPException(status_code=400, detail=f"Invalid xBD label file: {e}")

    pre_np, post_np = _load_pair(pre_file, post_file)
    pred_mask = _run_model(inference.predict_mask, backbone, checkpoint, pre_np, post_np)
    classified = osm_export.classify_buildings(pred_mask, buildings, meta)
    geojson = osm_export.to_geojson(classified, classes, meta, inference.MODEL_CARDS[backbone]["label"],
                                    post_file.filename)
    return JSONResponse(geojson, media_type="application/geo+json")
