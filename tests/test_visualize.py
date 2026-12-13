"""
Tests for src/visualize.py (error map, overlays, PNG encoding) and src/inference.tile_metrics.
Usage:
    python -m pytest tests/test_visualize.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import visualize as viz
from src.inference import tile_metrics
from src.metrics import XBDMetrics, IGNORE_INDEX

GREEN, BLUE, MAGENTA, RED = (viz.ERROR_COLORS[k] for k in
                             (viz.ERR_CORRECT, viz.ERR_MISSED, viz.ERR_FALSE, viz.ERR_WRONG_CLASS))

# Hand-made 4x4 example (255 = ignore)
TARGET = np.array([
    [0, 0, 1, 1],
    [0, 2, 2, 3],
    [4, 4, 0, 255],
    [255, 1, 3, 0],
], dtype=np.uint8)
PRED = np.array([
    [0, 1, 1, 0],   # bg ok | false bld | correct | missed
    [0, 2, 3, 3],   # bg ok | correct | wrong class | correct
    [4, 1, 2, 4],   # correct | wrong class | false bld | ignore
    [3, 1, 0, 0],   # ignore | correct | missed | bg ok
], dtype=np.uint8)

N, C, M, F, W = viz.ERR_NONE, viz.ERR_CORRECT, viz.ERR_MISSED, viz.ERR_FALSE, viz.ERR_WRONG_CLASS
EXPECTED_CATEGORIES = np.array([
    [N, F, C, M],
    [N, C, W, C],
    [C, W, F, N],
    [N, C, M, N],
], dtype=np.uint8)


def test_error_categories_4x4():
    np.testing.assert_array_equal(viz.error_categories(PRED, TARGET), EXPECTED_CATEGORIES)


def test_error_map_colours_4x4():
    rgba, counts = viz.error_map(PRED, TARGET)
    assert rgba.shape == (4, 4, 4) and rgba.dtype == np.uint8
    expected_rgb = {C: GREEN, M: BLUE, F: MAGENTA, W: RED}
    for (y, x), cat in np.ndenumerate(EXPECTED_CATEGORIES):
        if cat == N:
            assert rgba[y, x, 3] == 0, f"pixel {(y, x)} should be transparent"
        else:
            assert tuple(rgba[y, x, :3]) == expected_rgb[cat], f"pixel {(y, x)} has wrong colour"
            assert rgba[y, x, 3] == 255
    assert counts == {"Correct building": 5, "Missed building": 2, "False building": 2, "Wrong damage class": 2}


def test_ignore_pixels_transparent_even_if_predicted_building():
    target = np.full((3, 3), IGNORE_INDEX, dtype=np.uint8)
    pred = np.full((3, 3), 4, dtype=np.uint8)
    rgba, counts = viz.error_map(pred, target)
    assert (rgba[..., 3] == 0).all()
    assert sum(counts.values()) == 0
    # Ground-truth overlay must not colour ignore pixels either
    assert (viz.colorize_mask(target)[..., 3] == 0).all()


def test_ignore_pixels_excluded_from_metrics():
    m = tile_metrics(PRED, TARGET)
    cm = np.array(m["confusion_matrix"])
    assert cm.sum() == int((TARGET != IGNORE_INDEX).sum()) == 14
    # Changing predictions on ignore pixels must not change any score
    pred2 = PRED.copy()
    pred2[TARGET == IGNORE_INDEX] = 0
    assert tile_metrics(pred2, TARGET) == m
    # And the result equals XBDMetrics applied directly
    ref = XBDMetrics()
    ref.update(PRED, TARGET)
    assert m == ref.compute()


def test_sanitize_target():
    raw = np.array([[0, 1, 5], [4, 200, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(viz.sanitize_target(raw), [[0, 1, 255], [4, 255, 255]])
    rgb = np.stack([raw, raw * 0, raw * 0], axis=-1)  # masks saved as RGB use channel 0
    np.testing.assert_array_equal(viz.sanitize_target(rgb), viz.sanitize_target(raw))


def test_overlay_and_png_roundtrip():
    rgb = np.full((4, 4, 3), 100, dtype=np.uint8)
    out = viz.overlay_mask(rgb, TARGET, alpha=1.0)
    assert tuple(out[0, 2]) == viz.DAMAGE_COLORS[1]          # class 1 fully coloured
    assert tuple(out[0, 0]) == (100, 100, 100)                # background untouched
    assert tuple(out[2, 3]) == (100, 100, 100)                # ignore untouched
    np.testing.assert_array_equal(viz.overlay_mask(rgb, TARGET, alpha=0.0), rgb)
    for arr in (TARGET, out, viz.error_map(PRED, TARGET)[0]):
        np.testing.assert_array_equal(viz.decode_png_b64(viz.encode_png_b64(arr)), arr)
    with pytest.raises(ValueError):
        viz.png_bytes(np.zeros((2, 2), dtype=np.float32))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
