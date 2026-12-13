"""
Tests for the building-level GeoJSON export (src/osm_export.py) and the /export/geojson endpoint.
Usage:
    python -m pytest tests/test_osm_export.py -v
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import osm_export

SIZE = 128
LON0, LAT0, DEG_PER_PX = -90.0, 14.0, 1e-5


def _square(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _wkt(ring):
    return "POLYGON ((" + ", ".join(f"{x} {y}" for x, y in ring) + "))"


def _label(buildings):
    """Synthetic xBD label file: buildings = [(uid, subtype, pixel square)], lng/lat = linear transform of pixels."""
    xy, lnglat = [], []
    for uid, subtype, sq in buildings:
        ring = _square(*sq)
        props = {"feature_type": "building", "subtype": subtype, "uid": uid}
        xy.append({"properties": props, "wkt": _wkt(ring)})
        lnglat.append({"properties": props,
                       "wkt": _wkt([(LON0 + x * DEG_PER_PX, LAT0 - y * DEG_PER_PX) for x, y in ring])})
    return {"features": {"lng_lat": lnglat, "xy": xy},
            "metadata": {"disaster": "test-event", "disaster_type": "flooding",
                         "capture_date": "2026-08-01T00:00:00Z", "width": SIZE, "height": SIZE}}


LABEL = _label([
    ("a", "destroyed", (10, 10, 40, 40)),
    ("b", "no-damage", (60, 10, 90, 40)),
    ("c", "major-damage", (10, 60, 40, 90)),   # predicted mostly major, some minor
    ("d", "minor-damage", (60, 60, 90, 90)),   # predicted background -> not detected
])


def _pred():
    p = np.zeros((SIZE, SIZE), np.uint8)
    p[10:40, 10:40] = 4
    p[10:40, 60:90] = 1
    p[60:90, 10:40] = 3
    p[60:70, 10:40] = 2
    return p


def test_parse_polygon_wkt_with_hole():
    rings = osm_export.parse_polygon_wkt("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 2 1, 2 2, 1 1))")
    assert len(rings) == 2 and rings[0][1] == (4.0, 0.0)
    with pytest.raises(ValueError):
        osm_export.parse_polygon_wkt("POINT (1 2)")


def test_classify_majority_vote_and_not_detected():
    buildings, meta = osm_export.load_xbd_buildings(json.dumps(LABEL))
    got = {b["uid"]: b for b in osm_export.classify_buildings(_pred(), buildings, meta)}
    assert got["a"]["predicted_damage"] == "destroyed" and got["a"]["confidence"] > 0.95
    assert got["b"]["predicted_damage"] == "no-damage"
    assert got["c"]["predicted_damage"] == "major-damage" and 0.5 < got["c"]["confidence"] < 0.8
    assert got["d"]["predicted_damage"] == osm_export.NOT_DETECTED


def test_geojson_is_valid_wgs84_and_filtered():
    gj, classified = osm_export.export_geojson(_pred(), json.dumps(LABEL).encode(), model="M", tile="t1")
    assert gj["type"] == "FeatureCollection" and len(classified) == 4
    assert {f["properties"]["predicted_damage"] for f in gj["features"]} == {"destroyed", "major-damage"}
    for f in gj["features"]:
        ring = f["geometry"]["coordinates"][0]
        assert ring[0] == ring[-1]                                    # closed
        assert all(-180 <= x <= 180 and -90 <= y <= 90 for x, y in ring)
        assert abs(ring[0][0] - LON0) < 0.01 and abs(ring[0][1] - LAT0) < 0.01  # [lon, lat] order
        area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:]))
        assert area > 0                                               # RFC 7946 counter-clockwise exterior
        p = f["properties"]
        assert p["review_status"] == "unverified" and "NOT verified" in p["note"]
        assert p["disaster"] == "test-event" and p["xbd_label"] and p["model"] == "M"
        assert not any(k.startswith(("building", "destroyed:")) for k in p)  # no ready-to-upload OSM tags
    json.dumps(gj)  # serialisable


def test_label_scaled_to_prediction_size():
    """Label pixel coords refer to metadata width/height; a 2x larger prediction must still line up."""
    buildings, meta = osm_export.load_xbd_buildings(LABEL)
    big = np.kron(_pred(), np.ones((2, 2), np.uint8))
    got = {b["uid"]: b["predicted_damage"] for b in osm_export.classify_buildings(big, buildings, meta)}
    assert got["a"] == "destroyed" and got["b"] == "no-damage"


def test_rejects_non_xbd_json():
    with pytest.raises(ValueError):
        osm_export.load_xbd_buildings(b'{"type": "FeatureCollection", "features": []}')


# ----------------------------------------------------------------------------- API

from tests.test_api import client, _files, _pair, _params  # noqa: E402,F401  (reuse the random-checkpoint fixture)


def test_api_export_geojson(client):
    pre, post = _pair()
    files = {**_files(pre, post), "label_file": ("label.json", json.dumps(LABEL).encode(), "application/json")}
    r = client.post("/export/geojson", files=files,
                    params={**_params(), "include": ",".join(osm_export.EXPORTABLE)})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/geo+json")
    body = r.json()
    assert body["type"] == "FeatureCollection" and len(body["features"]) == 4


def test_api_export_rejects_bad_input(client):
    pre, post = _pair()
    bad_label = {**_files(pre, post), "label_file": ("l.json", b"not json", "application/json")}
    assert client.post("/export/geojson", files=bad_label, params=_params()).status_code == 400
    ok_label = {**_files(pre, post), "label_file": ("l.json", json.dumps(LABEL).encode(), "application/json")}
    r = client.post("/export/geojson", files=ok_label, params={**_params(), "include": "building=yes"})
    assert r.status_code == 400
