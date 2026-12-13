"""
Streamlit Web Application for Satellite Building Damage Assessment.
Usage:
    streamlit run app/app.py

Tabs:
    Evaluate - an xBD tile with labels (uploaded, or picked from XBD_TEST_DIR / XBD_VAL_DIR):
               ground truth vs AI prediction, error map, per-tile metrics, confusion matrix, Grad-CAM.
    Predict  - a new pre/post pair without labels: AI prediction, Grad-CAM, damage distribution.
"""
import hashlib
import io
import json
import os
import sys
import threading
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add parent directory to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config  # noqa: F401  (loads .env so CHECKPOINT_DIR / DEVICE / XBD_*_DIR are honoured)
from src.utils import get_device
from src.metrics import CLASS_NAMES, IGNORE_INDEX
from src.explainability import generate_seg_gradcam
from src import inference
from src import osm_export
from src import visualize as viz

st.set_page_config(
    page_title="Disaster Damage Assessment (xBD)",
    page_icon="🛰️",
    layout="wide"
)

DEVICE = get_device(os.getenv("DEVICE", "").strip() or None)

_REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = inference.resolve_checkpoint_dir(_REPO_ROOT)

SAMPLE_DIRS = {
    "Test (XBD_TEST_DIR)": os.getenv("XBD_TEST_DIR"),
    "Hold / validation (XBD_VAL_DIR)": os.getenv("XBD_VAL_DIR"),
}
IMAGE_TYPES = ["png", "jpg", "jpeg", "tif", "tiff"]
ZOOM_DISPLAY_PX = 512  # zoomed crops are upscaled (nearest neighbour) so single pixels stay visible


# ----------------------------------------------------------------------------- model & cached compute

@st.cache_resource
def _model_lock():
    return threading.Lock()  # one forward/backward at a time on the shared model, across sessions


@st.cache_resource(max_entries=3)
def load_cached_model(backbone_name, ckpt_path):
    return inference.load_model(backbone_name, ckpt_path, DEVICE)


@st.cache_data(max_entries=16, show_spinner=False)
def run_prediction(backbone, ckpt_path, pair_key, _pre_rgb, _post_rgb):
    """Predicted class-id mask; cached on (model, input hash) so UI controls don't re-run the model."""
    with _model_lock():
        model = load_cached_model(backbone, ckpt_path)
        pre_t, post_t = inference.to_tensors(_pre_rgb, _post_rgb, DEVICE)
        return inference.predict_mask(model, pre_t, post_t)


@st.cache_data(max_entries=8, show_spinner=False)
def run_gradcam(backbone, ckpt_path, pair_key, _pre_rgb, _post_rgb):
    with _model_lock():
        model = load_cached_model(backbone, ckpt_path)
        pre_t, post_t = inference.to_tensors(_pre_rgb, _post_rgb, DEVICE)
        cam, _ = generate_seg_gradcam(model, pre_t, post_t)
        return cam


@st.cache_data(show_spinner=False)
def list_tiles(data_dir):
    """{disaster: [tile ids]} for every complete (pre, post, target) triplet in an xBD split folder."""
    images, targets = Path(data_dir) / "images", Path(data_dir) / "targets"
    if not images.is_dir() or not targets.is_dir():
        return {}
    by_event = {}
    for f in sorted(targets.glob("*_post_disaster_target.png")):
        tile_id = f.name.replace("_post_disaster_target.png", "")
        if (images / f"{tile_id}_pre_disaster.png").is_file() and (images / f"{tile_id}_post_disaster.png").is_file():
            by_event.setdefault(tile_id.rsplit("_", 1)[0], []).append(tile_id)
    return by_event


def _digest(*blobs):
    h = hashlib.sha1()
    for b in blobs:
        h.update(b)
    return h.hexdigest()


def _decode_rgb(data, label):
    try:
        return np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    except Exception as e:
        st.error(f"Could not read the {label} image: {e}")
        st.stop()


def _check_pair(pre_rgb, post_rgb):
    if pre_rgb.shape != post_rgb.shape:
        st.error(f"Pre ({pre_rgb.shape[1]}x{pre_rgb.shape[0]}) and post ({post_rgb.shape[1]}x{post_rgb.shape[0]}) "
                 "images must have identical dimensions (co-registered pair).")
        st.stop()


# ----------------------------------------------------------------------------- display helpers

def crop_controls(key, h, w):
    """Synced zoom/crop selector; returns (y0, y1, x0, x1) applied to every panel."""
    c1, c2, c3 = st.columns([1, 2, 2])
    zoom = c1.select_slider("Zoom", options=[1, 2, 4, 8], value=1, format_func=lambda z: f"{z}x", key=f"{key}_zoom")
    if zoom == 1:
        return 0, h, 0, w
    cx = c2.slider("Horizontal centre (%)", 0, 100, 50, key=f"{key}_cx")
    cy = c3.slider("Vertical centre (%)", 0, 100, 50, key=f"{key}_cy")
    ch, cw = h // zoom, w // zoom
    y0 = int(np.clip(round(cy / 100 * h - ch / 2), 0, h - ch))
    x0 = int(np.clip(round(cx / 100 * w - cw / 2), 0, w - cw))
    st.caption(f"Showing pixels x {x0}–{x0 + cw}, y {y0}–{y0 + ch} in every panel.")
    return y0, y0 + ch, x0, x0 + cw


def crop_view(img, box):
    """Crop to the shared box; small (zoomed) crops are upscaled with nearest neighbour."""
    y0, y1, x0, x1 = box
    crop = np.ascontiguousarray(img[y0:y1, x0:x1])
    if crop.shape[0] < ZOOM_DISPLAY_PX:
        size = (round(ZOOM_DISPLAY_PX * crop.shape[1] / crop.shape[0]), ZOOM_DISPLAY_PX)
        crop = np.array(Image.fromarray(crop).resize(size, Image.NEAREST))
    return crop


def show_panels(panels, box):
    """One row of images, all cropped to the same box."""
    for col, (img, caption) in zip(st.columns(len(panels)), panels):
        col.image(crop_view(img, box), caption=caption, width="stretch")


def swatch(rgb, label):
    return (f'<span style="display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;'
            f'vertical-align:middle;background:{viz.hex_color(rgb)}"></span>{label}')


def error_map_on_image(post_rgb, err_rgba, opacity):
    """Error colours over a dimmed greyscale post image so the categories stand out."""
    grey = post_rgb.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.45
    return viz.blend_rgba(grey, err_rgba, opacity)


def confusion_figure(cm):
    cm = np.asarray(cm, dtype=np.float64)
    rows = cm.sum(axis=1, keepdims=True)
    frac = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
    names = [viz.DAMAGE_LABELS[c] for c in range(5)]

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            n = int(cm[i, j])
            txt = f"{n / 1e6:.2f}M" if n >= 1e6 else (f"{n / 1e3:.1f}k" if n >= 1e3 else str(n))
            ax.text(j, i, f"{txt}\n{frac[i, j]:.0%}", ha="center", va="center", fontsize=7.5,
                    color="white" if frac[i, j] > 0.55 else "#222222")
    ax.set_xticks(range(5), names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(5), names, fontsize=8)
    ax.set_xlabel("AI prediction")
    ax.set_ylabel("Ground truth")
    ax.set_title("Pixel confusion matrix (colour = row share)", fontsize=9)
    fig.tight_layout()
    return fig


def osm_export_section(pred, label_bytes, backbone, title, key):
    """Building-level GeoJSON download for OSM / HOT review (needs the xBD label file for coordinates)."""
    st.markdown("---")
    st.subheader("🗺️ Export for OpenStreetMap / HOT review")
    if label_bytes is None:
        st.info("To export buildings with map coordinates, provide the tile's xBD label file "
                "(`labels/<tile>_post_disaster.json`). It holds each building's outline in pixels and in "
                "longitude/latitude.")
        return
    include = st.multiselect("Predicted classes to export", osm_export.EXPORTABLE,
                             default=osm_export.DEFAULT_EXPORT, key=f"{key}_osm_classes")
    try:
        geojson, classified = osm_export.export_geojson(
            pred, label_bytes, include, model=inference.MODEL_CARDS[backbone]["label"], tile=title)
    except (ValueError, KeyError) as e:
        st.error(f"Could not read the xBD label file: {e}")
        return
    if not classified:
        st.info("The label file has no building footprints for this tile.")
        return

    counts = pd.Series([b["predicted_damage"] for b in classified]).value_counts()
    c1, c2 = st.columns([1, 1])
    with c1:
        st.dataframe(pd.DataFrame([{"Predicted": k, "Buildings": int(counts.get(k, 0)),
                                    "Exported": "✓" if k in include else ""} for k in osm_export.EXPORTABLE]),
                     hide_index=True, width="stretch")
    with c2:
        n = len(geojson["features"])
        st.download_button(f"⬇️ Download GeoJSON ({n} buildings)",
                           data=json.dumps(geojson, indent=1).encode(),
                           file_name=f"{Path(title).stem}_damage_candidates.geojson",
                           mime="application/geo+json", disabled=n == 0, key=f"{key}_osm_dl",
                           width="stretch")
        if any(b.get("label") for b in classified):
            agree = [b for b in classified if b.get("label") in osm_export.DAMAGE_NAMES.values()]
            if agree:
                share = np.mean([b["predicted_damage"] == b["label"] for b in agree])
                st.caption(f"Building-level agreement with the xBD expert labels on this tile: **{share:.0%}** "
                           f"({len(agree)} labelled buildings).")
    st.warning(
        "**These are candidates to check, not OpenStreetMap data.** OSM does not allow unreviewed AI-generated "
        "edits, and the model gets about half of its minor-damage calls wrong. Ways to use the file:\n"
        "- **JOSM:** open it as a reference layer, check each building against post-disaster imagery that is "
        "licensed for OSM, and tag confirmed damage by hand as the HOT project's instructions say.\n"
        "- **MapRoulette:** create a challenge from the file; each building becomes one task for a mapper to verify.\n"
        "- **HOT activation:** share it with the coordinators as a layer for deciding which areas to map first.\n\n"
        "xBD tiles cover past events that are already labelled, so for real contributions run the model on imagery "
        "of a current event."
    )


# ----------------------------------------------------------------------------- sidebar

def sidebar():
    st.sidebar.header("Model")
    options = list(inference.MODEL_CARDS)
    backbone = st.sidebar.selectbox(
        "Backbone",
        options,
        index=options.index(inference.DEFAULT_BACKBONE),
        format_func=lambda b: f"{inference.MODEL_CARDS[b]['label']}  ({b})"
    )
    default_ckpt = CHECKPOINT_DIR / inference.checkpoint_name(backbone)
    ckpt_path = st.sidebar.text_input("Checkpoint (.pth)", value=str(default_ckpt), key=f"ckpt_{backbone}").strip()
    ckpt_ok = bool(ckpt_path) and os.path.isfile(ckpt_path)
    if ckpt_ok:
        st.sidebar.success("✓ Checkpoint found")
    else:
        st.sidebar.warning("⚠️ No checkpoint at this path")
    opacity = st.sidebar.slider("Overlay opacity", 0.0, 1.0, 0.55, 0.05)
    st.sidebar.caption(f"Compute device: `{DEVICE}`")

    st.sidebar.markdown("---")
    st.sidebar.markdown("#### Damage classes")
    st.sidebar.markdown("<br>".join(swatch(viz.DAMAGE_COLORS[c], f"{c}: {viz.DAMAGE_LABELS[c]}") for c in range(1, 5)),
                        unsafe_allow_html=True)
    st.sidebar.markdown("#### Error map")
    st.sidebar.markdown("<br>".join(swatch(viz.ERROR_COLORS[k], viz.ERROR_LABELS[k]) for k in viz.ERROR_COLORS)
                        + "<br><small>Background and ignored pixels are transparent.</small>",
                        unsafe_allow_html=True)

    st.sidebar.markdown("---")
    with st.sidebar.expander("About these models"):
        st.dataframe(pd.DataFrame([
            {"Backbone": card["label"],
             "Stage 1 composite": f"{card['stage1_composite']:.3f}",
             "Stage 2 composite (official test)": f"{card['stage2_composite']:.3f} ± {card['stage2_composite_std']:.3f}",
             "Latency 1024² (ms)": card["latency_ms_1024"]}
            for card in inference.MODEL_CARDS.values()
        ]), hide_index=True)
        st.markdown(
            "**Note:** " + inference.SCORES_NOTE + "\n\n"
            "The bundled checkpoints are the Stage 2 models (trained on xBD tier1 + tier3, selected on *hold*). "
            "Minor damage is the weakest class (F1 ≈ 0.45–0.56)."
        )

    return backbone, (ckpt_path if ckpt_ok else None), opacity


# ----------------------------------------------------------------------------- tabs

def evaluate_tab(backbone, ckpt_path, opacity):
    source = st.radio("Input", ["Sample from local xBD folder", "Upload files"], horizontal=True, key="eval_source")

    if source == "Upload files":
        c1, c2, c3 = st.columns(3)
        pre_file = c1.file_uploader("Pre-disaster image", type=IMAGE_TYPES, key="eval_pre")
        post_file = c2.file_uploader("Post-disaster image", type=IMAGE_TYPES, key="eval_post")
        target_file = c3.file_uploader("Ground-truth mask (*_target.png, values 0-4)", type=["png", "tif", "tiff"],
                                       key="eval_target")
        label_file = st.file_uploader("Optional: xBD label file (*_post_disaster.json), for the OpenStreetMap "
                                      "export", type=["json"], key="eval_label")
        if not (pre_file and post_file and target_file):
            st.info("Upload a pre image, a post image and the matching ground-truth mask.")
            return
        pre_bytes, post_bytes, target_bytes = pre_file.getvalue(), post_file.getvalue(), target_file.getvalue()
        label_bytes = label_file.getvalue() if label_file else None
        title = post_file.name
    else:
        dirs = {name: d for name, d in SAMPLE_DIRS.items() if d and list_tiles(d)}
        if not dirs:
            st.info("No local xBD folder found. Set XBD_TEST_DIR or XBD_VAL_DIR in .env to a folder with "
                    "images/ and targets/, or switch to 'Upload files'.")
            return
        c1, c2, c3 = st.columns(3)
        split = c1.selectbox("Split", list(dirs))
        tiles = list_tiles(dirs[split])
        event = c2.selectbox("Disaster", sorted(tiles), format_func=lambda e: f"{e} ({len(tiles[e])} tiles)")
        tile_id = c3.selectbox("Tile", tiles[event])
        root = Path(dirs[split])
        pre_bytes = (root / "images" / f"{tile_id}_pre_disaster.png").read_bytes()
        post_bytes = (root / "images" / f"{tile_id}_post_disaster.png").read_bytes()
        target_bytes = (root / "targets" / f"{tile_id}_post_disaster_target.png").read_bytes()
        label_path = root / "labels" / f"{tile_id}_post_disaster.json"
        label_bytes = label_path.read_bytes() if label_path.is_file() else None
        title = tile_id
        if "VAL" in split:
            st.caption("The hold split was used to select the Stage 2 checkpoints, so scores on these tiles are "
                       "slightly optimistic. Use XBD_TEST_DIR for unbiased numbers.")

    pre_rgb, post_rgb = _decode_rgb(pre_bytes, "pre-disaster"), _decode_rgb(post_bytes, "post-disaster")
    _check_pair(pre_rgb, post_rgb)
    try:
        target = viz.sanitize_target(np.array(Image.open(io.BytesIO(target_bytes))))
    except Exception as e:
        st.error(f"Could not read the ground-truth mask: {e}")
        return
    if target.shape != pre_rgb.shape[:2]:
        st.error(f"Ground-truth mask ({target.shape[1]}x{target.shape[0]}) must have the same size as the images "
                 f"({pre_rgb.shape[1]}x{pre_rgb.shape[0]}).")
        return
    if (target == IGNORE_INDEX).all():
        st.error("The ground-truth mask has no pixels with class values 0-4. Use the xBD '*_target.png' label "
                 "mask (class ids), not a colour visualisation.")
        return

    key = _digest(pre_bytes, post_bytes)
    with st.spinner("Running Siamese-FPN inference..."):
        pred = run_prediction(backbone, ckpt_path, key, pre_rgb, post_rgb)
    metrics = inference.tile_metrics(pred, target)
    err_rgba, err_counts = viz.error_map(pred, target)

    st.markdown(f"#### {title}")
    h, w = target.shape
    box = crop_controls("eval", h, w)
    show_panels([
        (pre_rgb, "Pre-disaster"),
        (post_rgb, "Post-disaster"),
        (viz.overlay_mask(post_rgb, target, opacity), "Ground truth"),
        (viz.overlay_mask(post_rgb, pred, opacity), f"AI prediction ({inference.MODEL_CARDS[backbone]['label']})"),
        (error_map_on_image(post_rgb, err_rgba, opacity), "Error map"),
    ], box)
    st.markdown(" &nbsp; ".join(f"{swatch(viz.ERROR_COLORS[k], viz.ERROR_LABELS[k])} "
                                f"({err_counts[viz.ERROR_LABELS[k]]:,} px)" for k in viz.ERROR_COLORS),
                unsafe_allow_html=True)

    if st.toggle("Show Seg-Grad-CAM heatmap", key="eval_cam"):
        with st.spinner("Computing Seg-Grad-CAM..."):
            cam = run_gradcam(backbone, ckpt_path, key, pre_rgb, post_rgb)
        cols = st.columns(5)
        cols[0].image(crop_view(viz.overlay_heatmap(post_rgb, cam, alpha=0.5), box),
                      caption="Seg-Grad-CAM (head[0])", width="stretch")
        cols[1].caption("Attribution for building classes at the fused-FPN head layer. It mostly shows *where* the "
                        "model finds buildings, not *why* it assigns a damage class.")

    st.markdown("---")
    st.subheader("Tile metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Localization F1", f"{metrics['f1_localization']:.3f}")
    m2.metric("Damage F1 (harmonic)", f"{metrics['f1_damage_harmonic']:.3f}")
    m3.metric("Composite", f"{metrics['xview2_style_composite']:.3f}")
    m4.metric("Ignored pixels (255)", f"{int((target == IGNORE_INDEX).sum()):,}")
    st.caption("Pixel-level xView2-style scores for this tile only. A damage class absent from both the ground truth "
               "and the prediction scores F1 = 0, which pulls the harmonic damage F1 and the composite towards 0, "
               "so single-tile scores are much harsher than dataset-level scores.")

    cm = np.asarray(metrics["confusion_matrix"])
    t1, t2 = st.columns([1, 1])
    with t1:
        st.markdown("**Per-class damage F1** (on ground-truth building pixels)")
        st.dataframe(pd.DataFrame([
            {"Class": viz.DAMAGE_LABELS[c],
             "F1": round(metrics["per_class_f1"][CLASS_NAMES[c]], 3),
             "GT pixels": metrics["gt_pixel_support"][CLASS_NAMES[c]],
             "Predicted pixels": int(cm[:, c].sum()),
             "Note": "absent from tile" if metrics["gt_pixel_support"][CLASS_NAMES[c]] == 0 else ""}
            for c in range(1, 5)
        ]), hide_index=True, width="stretch")
    with t2:
        fig = confusion_figure(cm)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    osm_export_section(pred, label_bytes, backbone, title, "eval")


def predict_tab(backbone, ckpt_path, opacity):
    c1, c2 = st.columns(2)
    pre_file = c1.file_uploader("Pre-disaster image (RGB)", type=IMAGE_TYPES, key="pred_pre")
    post_file = c2.file_uploader("Post-disaster image (RGB)", type=IMAGE_TYPES, key="pred_post")
    label_file = st.file_uploader("Optional: xBD label file (*_post_disaster.json), for the OpenStreetMap export",
                                  type=["json"], key="pred_label")
    if not (pre_file and post_file):
        st.info("Upload a co-registered pre/post image pair (xBD tiles are 1024x1024).")
        return

    pre_bytes, post_bytes = pre_file.getvalue(), post_file.getvalue()
    pre_rgb, post_rgb = _decode_rgb(pre_bytes, "pre-disaster"), _decode_rgb(post_bytes, "post-disaster")
    _check_pair(pre_rgb, post_rgb)

    key = _digest(pre_bytes, post_bytes)
    with st.spinner("Running Siamese-FPN inference..."):
        pred = run_prediction(backbone, ckpt_path, key, pre_rgb, post_rgb)

    h, w = pred.shape
    box = crop_controls("pred", h, w)
    panels = [
        (pre_rgb, "Pre-disaster"),
        (post_rgb, "Post-disaster"),
        (viz.overlay_mask(post_rgb, pred, opacity), f"AI prediction ({inference.MODEL_CARDS[backbone]['label']})"),
    ]
    if st.toggle("Show Seg-Grad-CAM heatmap", key="pred_cam"):
        with st.spinner("Computing Seg-Grad-CAM..."):
            cam = run_gradcam(backbone, ckpt_path, key, pre_rgb, post_rgb)
        panels.append((viz.overlay_heatmap(post_rgb, cam, alpha=0.5), "Seg-Grad-CAM (head[0])"))
    show_panels(panels, box)

    st.markdown("---")
    st.subheader("Damage distribution")
    summary = inference.damage_summary(pred)
    if summary["building_pixel_count"] == 0:
        st.info("No building pixels detected in this image pair.")
        osm_export_section(pred, label_file.getvalue() if label_file else None, backbone, post_file.name, "pred")
        return
    cols = st.columns(5)
    cols[0].metric("Building pixels", f"{summary['building_pixel_count']:,}",
                   f"{summary['building_coverage_percent']:.1f}% of image", delta_color="off")
    for col, c in zip(cols[1:], range(1, 5)):
        name = CLASS_NAMES[c]
        col.metric(viz.DAMAGE_LABELS[c], f"{summary['damage_distribution'][name] * 100:.1f}%",
                   f"{summary['raw_counts'][name]:,} px", delta_color="off")
    st.caption("Share of predicted building pixels per damage class.")

    osm_export_section(pred, label_file.getvalue() if label_file else None, backbone, post_file.name, "pred")


def main():
    st.title("🛰️ Satellite Building Damage Assessment")
    st.caption("Siamese-FPN on xBD: compare ground truth with AI predictions, or assess a new image pair.")

    backbone, ckpt_path, opacity = sidebar()
    if ckpt_path is None:
        expected = CHECKPOINT_DIR / inference.checkpoint_name(backbone)
        st.error(f"No checkpoint found for **{inference.MODEL_CARDS[backbone]['label']}**. Expected `{expected}`.\n\n"
                 "Set `CHECKPOINT_DIR` in `.env` to a folder containing `best_<backbone>.pth` files "
                 "(e.g. `xbd_models_e30/seed43/`), or enter a checkpoint path in the sidebar.")
        st.stop()
    try:
        load_cached_model(backbone, ckpt_path)
    except Exception as e:
        st.error(f"The checkpoint `{ckpt_path}` could not be loaded for {backbone}: {e}")
        st.stop()

    tab_eval, tab_pred = st.tabs(["Evaluate (xBD tile with labels)", "Predict (new image pair)"])
    with tab_eval:
        evaluate_tab(backbone, ckpt_path, opacity)
    with tab_pred:
        predict_tab(backbone, ckpt_path, opacity)


if __name__ == "__main__":
    main()
