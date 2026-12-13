"""
Building-level GeoJSON export of a predicted damage mask, for review by OpenStreetMap / HOT mappers.

The model predicts a damage class per pixel. An xBD label file (labels/<tile>_post_disaster.json) holds every
building footprint twice: in pixel coordinates ("xy") and in longitude/latitude ("lng_lat"). Each footprint is
rasterised onto the predicted mask, the building gets the majority predicted damage class of its pixels, and the
result is written as an RFC 7946 GeoJSON FeatureCollection (WGS84, [lon, lat]) with one Polygon per building.

The output is a list of *candidates to check*, not OSM data: it carries no OSM tags and must not be uploaded to
OpenStreetMap as-is (OSM forbids unreviewed automated imports). Intended uses: a reference layer in JOSM,
a MapRoulette challenge (one task per feature), or a prioritisation layer shared with a HOT activation.
"""
import json
import re
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageDraw

from .metrics import CLASS_NAMES

DAMAGE_NAMES = {1: "no-damage", 2: "minor-damage", 3: "major-damage", 4: "destroyed"}
NOT_DETECTED = "not-detected"
EXPORTABLE = list(DAMAGE_NAMES.values()) + [NOT_DETECTED]
DEFAULT_EXPORT = ["major-damage", "destroyed"]  # what a damage-mapping task usually wants checked first
MIN_DETECTED_SHARE = 0.25  # below this share of footprint pixels predicted as building -> "not-detected"

REVIEW_NOTE = ("AI prediction, NOT verified. Do not upload to OpenStreetMap as-is. Check this building against "
               "post-disaster imagery that is licensed for OSM, then tag it by hand following the HOT project's "
               "instructions.")

_RING_RE = re.compile(r"\(([^()]+)\)")


def parse_polygon_wkt(wkt):
    """'POLYGON ((x y, x y, ...), (hole...))' -> list of rings, each a list of (x, y) floats."""
    if not wkt.strip().upper().startswith("POLYGON"):
        raise ValueError(f"only POLYGON geometries are supported, got: {wkt[:40]}")
    rings = []
    for ring in _RING_RE.findall(wkt):
        pts = [tuple(float(v) for v in pair.split()[:2]) for pair in ring.split(",") if pair.strip()]
        if len(pts) >= 3:
            rings.append(pts)
    if not rings:
        raise ValueError(f"empty polygon: {wkt[:40]}")
    return rings


def _closed(ring):
    ring = [list(p) for p in ring]
    if ring[0] != ring[-1]:
        ring.append(list(ring[0]))
    return ring


def _ccw(ring):
    """RFC 7946: exterior rings counter-clockwise (shoelace sign in lon/lat)."""
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:]))
    return ring if area > 0 else ring[::-1]


def load_xbd_buildings(label_json):
    """Buildings from an xBD label file (dict, JSON string or bytes): uid, xy rings, lng_lat rings, label."""
    data = json.loads(label_json) if isinstance(label_json, (str, bytes, bytearray)) else label_json
    try:
        feats = data["features"]
        xy = {f["properties"]["uid"]: f for f in feats["xy"]}
        lnglat = feats["lng_lat"]
    except (KeyError, TypeError) as e:
        raise ValueError("not an xBD label file: expected features.xy and features.lng_lat") from e
    buildings = []
    for f in lnglat:
        props = f.get("properties", {})
        if props.get("feature_type", "building") != "building" or props.get("uid") not in xy:
            continue
        buildings.append({
            "uid": props["uid"],
            "label": props.get("subtype"),  # absent in *_pre_disaster.json; "un-classified" is possible
            "xy": parse_polygon_wkt(xy[props["uid"]]["wkt"]),
            "lng_lat": parse_polygon_wkt(f["wkt"]),
        })
    return buildings, data.get("metadata", {})


def classify_buildings(pred_mask, buildings, metadata=None):
    """Majority predicted damage class inside each footprint. Adds prediction fields to copies of `buildings`."""
    h, w = pred_mask.shape
    meta = metadata or {}
    sx = w / float(meta.get("width") or w)  # label pixel coords refer to the label's own image size
    sy = h / float(meta.get("height") or h)
    out = []
    for b in buildings:
        canvas = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(canvas)
        for i, ring in enumerate(b["xy"]):
            draw.polygon([(x * sx, y * sy) for x, y in ring], fill=0 if i else 1)  # later rings are holes
        inside = np.asarray(canvas, dtype=bool)
        n = int(inside.sum())
        counts = np.bincount(pred_mask[inside].astype(np.int64), minlength=5)[:5] if n else np.zeros(5, int)
        building_px = int(counts[1:].sum())
        detected = building_px / n if n else 0.0
        if n == 0 or detected < MIN_DETECTED_SHARE:
            damage, confidence = NOT_DETECTED, 1.0 - detected
        else:
            cls = int(np.argmax(counts[1:]) + 1)
            damage, confidence = DAMAGE_NAMES[cls], counts[cls] / building_px
        out.append({**b, "pixels": n, "detected_share": detected, "predicted_damage": damage,
                    "confidence": float(confidence),
                    "class_shares": {CLASS_NAMES[c]: (counts[c] / building_px if building_px else 0.0)
                                     for c in range(1, 5)}})
    return out


def to_geojson(classified, include=DEFAULT_EXPORT, metadata=None, model=None, tile=None):
    """GeoJSON FeatureCollection (dict) of the classified buildings whose predicted_damage is in `include`."""
    meta = metadata or {}
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    features = []
    for b in classified:
        if b["predicted_damage"] not in include:
            continue
        rings = [_closed(r) for r in b["lng_lat"]]
        rings = [_ccw(rings[0])] + [_ccw(r)[::-1] for r in rings[1:]]  # holes clockwise
        props = {
            "id": b["uid"],
            "predicted_damage": b["predicted_damage"],
            "confidence": round(b["confidence"], 3),
            "detected_share": round(b["detected_share"], 3),
            **{f"share_{k}": round(v, 3) for k, v in b["class_shares"].items()},
            "review_status": "unverified",
            "note": REVIEW_NOTE,
            "source": "AI prediction (Siamese-FPN, xBD-trained)",
            "model": model,
            "tile": tile,
            "disaster": meta.get("disaster"),
            "disaster_type": meta.get("disaster_type"),
            "imagery_date": meta.get("capture_date"),
            "created": created,
        }
        if b.get("label"):
            props["xbd_label"] = b["label"]  # expert label shipped with xBD, for comparison
        features.append({"type": "Feature", "id": b["uid"],
                         "geometry": {"type": "Polygon", "coordinates": rings},
                         "properties": {k: v for k, v in props.items() if v is not None}})
    return {"type": "FeatureCollection", "features": features}


def export_geojson(pred_mask, label_json, include=DEFAULT_EXPORT, model=None, tile=None):
    """One call: xBD label file + predicted mask -> (GeoJSON dict, per-building list)."""
    buildings, meta = load_xbd_buildings(label_json)
    classified = classify_buildings(pred_mask, buildings, meta)
    return to_geojson(classified, include, meta, model, tile), classified
