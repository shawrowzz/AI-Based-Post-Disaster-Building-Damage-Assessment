"""
API tests on a synthetic image pair with a randomly initialised checkpoint (no trained weights needed).
Usage:
    python -m pytest tests/test_api.py -v
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient

from app import api
from src import inference
from src import visualize as viz
from src.metrics import XBDMetrics, IGNORE_INDEX
from src.model import SiameseFPN

BACKBONE = "resnet50.a1_in1k"
SIZE = 128


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    ckpt_dir = tmp_path_factory.mktemp("checkpoints").resolve()
    torch.manual_seed(0)
    model = SiameseFPN(backbone_name=BACKBONE, num_classes=5, pretrained=False)
    with torch.no_grad():  # sharpen the random classifier so predictions cover several classes
        model.head[-1].weight.mul_(50.0)
        model.head[-1].bias.zero_()
    torch.save({"backbone": BACKBONE, "epoch": 0, "state_dict": model.state_dict()},
               ckpt_dir / inference.checkpoint_name(BACKBONE))
    mp = pytest.MonkeyPatch()
    mp.setattr(api, "CHECKPOINT_DIR", ckpt_dir)
    mp.setattr(api, "LOADED_MODELS", {})
    yield TestClient(api.app)
    mp.undo()


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _pair(seed=0, size=SIZE):
    rng = np.random.default_rng(seed)
    pre = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    post = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    return pre, post


def _target(size=SIZE, seed=1):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 5, (size, size), dtype=np.uint8)
    t[:16, :16] = IGNORE_INDEX
    return t


def _files(pre, post, target=None):
    files = {"pre_file": ("pre.png", _png(pre), "image/png"), "post_file": ("post.png", _png(post), "image/png")}
    if target is not None:
        files["target_file"] = ("target.png", _png(target), "image/png")
    return files


def _params():
    return {"backbone": BACKBONE}


def test_models_lists_only_available(client):
    r = client.get("/models")
    assert r.status_code == 200
    body = r.json()
    assert [m["backbone"] for m in body["models"]] == [BACKBONE]
    assert body["models"][0]["stage1_composite"] == 0.704
    assert set(body["unavailable"]) == {"convnext_tiny.fb_in1k", "swin_tiny_patch4_window7_224"}


def test_evaluate_metrics_equal_xbdmetrics(client):
    pre, post = _pair()
    target = _target()
    r = client.post("/evaluate", params=_params(), files=_files(pre, post, target))
    assert r.status_code == 200, r.text
    body = r.json()

    pred = viz.decode_png_b64(body["mask_png"])
    assert pred.shape == target.shape and pred.max() <= 4
    assert len(np.unique(pred)) >= 3, "synthetic prediction should be non-trivial"

    # The returned mask is the model's prediction
    model = api.get_model(BACKBONE)
    pre_t, post_t = inference.to_tensors(pre, post, api.DEVICE)
    np.testing.assert_array_equal(pred, inference.predict_mask(model, pre_t, post_t))

    ref = XBDMetrics()
    ref.update(pred, target)
    expected = ref.compute()
    assert body["metrics"] == expected  # JSON floats round-trip exactly
    assert 0 < expected["f1_localization"] < 1
    cm = np.array(body["metrics"]["confusion_matrix"])
    assert cm.shape == (5, 5)
    # Ignore pixels (255) are excluded from metrics ...
    assert cm.sum() == int((target != IGNORE_INDEX).sum())
    assert body["ignored_pixel_count"] == 16 * 16

    # ... and drawn transparent in the error map
    err = viz.decode_png_b64(body["error_map_png"])
    assert err.shape == (SIZE, SIZE, 4)
    assert (err[target == IGNORE_INDEX, 3] == 0).all()
    expected_err, expected_counts = viz.error_map(pred, target)
    np.testing.assert_array_equal(err, expected_err)
    assert body["error_counts"] == expected_counts

    for k in ("prediction_overlay_png", "ground_truth_overlay_png"):
        assert viz.decode_png_b64(body[k]).shape == (SIZE, SIZE, 3)


def test_evaluate_rejects_mask_size_mismatch(client):
    pre, post = _pair()
    r = client.post("/evaluate", params=_params(), files=_files(pre, post, _target(size=SIZE // 2)))
    assert r.status_code == 400
    assert "same size" in r.json()["detail"]


def test_evaluate_rejects_mask_without_valid_classes(client):
    pre, post = _pair()
    r = client.post("/evaluate", params=_params(),
                    files=_files(pre, post, np.full((SIZE, SIZE), 200, dtype=np.uint8)))
    assert r.status_code == 400


def test_predict_return_mask(client):
    pre, post = _pair()
    r = client.post("/predict", params={**_params(), "return_mask": "true"}, files=_files(pre, post))
    assert r.status_code == 200, r.text
    body = r.json()
    mask = viz.decode_png_b64(body["mask_png"])
    assert mask.shape == (SIZE, SIZE)
    assert body["building_pixel_count"] == int(((mask >= 1) & (mask <= 4)).sum())
    assert viz.decode_png_b64(body["overlay_png"]).shape == (SIZE, SIZE, 3)
    # Without the flag, no images are returned
    r2 = client.post("/predict", params=_params(), files=_files(pre, post))
    assert "mask_png" not in r2.json()


def test_gradcam(client):
    pre, post = _pair()
    r = client.post("/gradcam", params=_params(), files=_files(pre, post))
    assert r.status_code == 200, r.text
    assert viz.decode_png_b64(r.json()["heatmap_png"]).shape == (SIZE, SIZE, 3)
    assert viz.decode_png_b64(r.json()["cam_png"]).shape == (SIZE, SIZE)


def test_error_codes(client):
    pre, post = _pair()
    # Missing checkpoint (default ConvNeXt is not in the temp checkpoint dir) -> 503
    r = client.post("/predict", files=_files(pre, post))
    assert r.status_code == 503 and "No trained checkpoint" in r.json()["detail"]
    # Unknown backbone -> 400
    assert client.post("/predict", params={"backbone": "vit_huge"}, files=_files(pre, post)).status_code == 400
    # Path traversal in checkpoint name -> 400
    r = client.post("/predict", params={**_params(), "checkpoint": "../x.pth"}, files=_files(pre, post))
    assert r.status_code == 400
    # Mismatched pair -> 400
    pre_small, _ = _pair(size=64)
    assert client.post("/predict", params=_params(), files=_files(pre_small, post)).status_code == 400
    # Oversized image -> 413
    big = np.zeros((api.MAX_SIDE + 1, 64, 3), dtype=np.uint8)
    assert client.post("/predict", params=_params(), files=_files(big, big)).status_code == 413


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
