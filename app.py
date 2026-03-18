import os
import time
import math
import json
from typing import Dict, List, Tuple, Any
from flask import Flask, render_template, request, jsonify
import pandas as pd
import requests

app = Flask(__name__)

# ------------------------
# TELEGRAM SETTINGS
# ------------------------

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# ------------------------
# LOAD DATA
# ------------------------

def _load_crime_data() -> pd.DataFrame:
    for path in ("crime_data.csv", os.path.join("data", "crime_data.csv")):
        if os.path.exists(path):
            return pd.read_csv(path)
    return pd.DataFrame(columns=["crime", "lat", "lng"])


crime_data = _load_crime_data()

def _crime_weight(label: str) -> int:
    s = str(label or "").lower()
    if "high" in s:
        return 3
    if "medium" in s:
        return 2
    return 1


def _compute_crime_grid(cell_deg: float) -> List[Dict]:
    """
    "District" overlay built from point data by bucketing into lat/lng grid cells.
    Each cell is classified into low/medium/high using dataset quantiles.
    """
    if not cell_deg or cell_deg <= 0:
        cell_deg = 0.35

    scores: Dict[Tuple[int, int], float] = {}
    counts: Dict[Tuple[int, int], int] = {}

    for _, row in crime_data.iterrows():
        try:
            lat = float(row["lat"])
            lng = float(row["lng"])
        except Exception:
            continue
        iy = math.floor(lat / cell_deg)
        ix = math.floor(lng / cell_deg)
        k = (iy, ix)
        scores[k] = scores.get(k, 0.0) + _crime_weight(row.get("crime", ""))
        counts[k] = counts.get(k, 0) + 1

    if not scores:
        return []

    vals = sorted(scores.values())

    def q(p: float) -> float:
        idx = int(round((len(vals) - 1) * p))
        return vals[max(0, min(len(vals) - 1, idx))]

    red_min = q(0.80)
    yellow_min = q(0.50)

    cells: List[Dict] = []
    for (iy, ix), score in scores.items():
        lat0 = iy * cell_deg
        lng0 = ix * cell_deg
        lat1 = lat0 + cell_deg
        lng1 = lng0 + cell_deg

        if score >= red_min:
            level = "high"
            color = "#ff2d55"
        elif score >= yellow_min:
            level = "medium"
            color = "#ffb020"
        else:
            level = "low"
            color = "#2ee59d"

        cells.append(
            {
                "bounds": [[lat0, lng0], [lat1, lng1]],
                "level": level,
                "color": color,
                "score": round(float(score), 3),
                "count": int(counts.get((iy, ix), 0)),
            }
        )

    return cells


def _load_district_geojson() -> Dict[str, Any]:
    path = os.getenv("DISTRICT_GEOJSON_PATH", "india_district.geojson")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


_district_geo = _load_district_geojson()


def _bbox_for_coords(coords: Any) -> Tuple[float, float, float, float]:
    """Compute bbox (minx, miny, maxx, maxy) from Polygon/MultiPolygon coordinates."""
    xs: List[float] = []
    ys: List[float] = []

    def _walk(c):
        if not isinstance(c, list):
            return
        if len(c) and isinstance(c[0], (int, float)):
            if len(c) >= 2:
                xs.append(float(c[0]))
                ys.append(float(c[1]))
            return
        for sub in c:
            _walk(sub)

    _walk(coords)
    if not xs or not ys:
        return 0.0, 0.0, 0.0, 0.0
    return min(xs), min(ys), max(xs), max(ys)


def _centroid_of_bbox(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    minx, miny, maxx, maxy = bbox
    return (miny + maxy) / 2.0, (minx + maxx) / 2.0


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Rough distance in km (used only for fallback averaging)."""
    R = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def _district_scores_from_points() -> Tuple[Dict[Tuple[str, str], float], Dict[Tuple[str, str], int], Dict[str, float]]:
    """
    Try to score each (state, district) by using point data near its centroid.
    Since our CSV only has lat/lng + crime label (no district name), we:
    - compute centroid of each district polygon
    - for that centroid, collect crime points within a small radius
    - fall back to state-wide average and then national average so every district gets a score
    """
    if not _district_geo or crime_data.empty:
        return {}, {}, {}

    # Pre-prepare crime points
    points: List[Tuple[float, float, int]] = []
    for _, row in crime_data.iterrows():
        try:
            lat = float(row["lat"])
            lng = float(row["lng"])
        except Exception:
            continue
        points.append((lat, lng, _crime_weight(row.get("crime", ""))))
    if not points:
        return {}, {}, {}

    # Global mean weight (national fallback)
    global_mean = sum(w for _, _, w in points) / len(points)

    # Approx state code by rough lat band; this is only to group averages by broad region.
    def _lat_band(lat: float) -> str:
        if lat < 15:
            return "S"
        if lat < 23:
            return "M"
        return "N"

    state_scores: Dict[str, float] = {}

    district_scores: Dict[Tuple[str, str], float] = {}
    district_counts: Dict[Tuple[str, str], int] = {}

    features = _district_geo.get("features") or []
    for feat in features:
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        state = str(props.get("NAME_1") or "").strip()
        district = str(props.get("NAME_2") or "").strip()
        if not state or not district:
            continue

        bbox = _bbox_for_coords(geom.get("coordinates"))
        if bbox == (0.0, 0.0, 0.0, 0.0):
            continue
        clat, clng = _centroid_of_bbox(bbox)

        # Gather points near centroid (within ~80 km)
        total = 0.0
        cnt = 0
        for plat, plng, w in points:
            if _haversine_km(clat, clng, plat, plng) <= 80.0:
                total += w
                cnt += 1
        key = (state, district)

        if cnt:
            score = total / cnt
            district_scores[key] = score
            district_counts[key] = cnt
            # update state approx bucket
            band = _lat_band(clat)
            prev = state_scores.get(band)
            if prev is None:
                state_scores[band] = score
            else:
                state_scores[band] = (prev + score) / 2.0
        else:
            # temporarily set to 0; will be filled from state/global after loop
            district_scores[key] = 0.0
            district_counts[key] = 0

    # Fill missing scores using state band, else global
    for (state, district), score in list(district_scores.items()):
        if district_counts[(state, district)] > 0:
            continue
        # infer lat band from any feature bbox again
        # (cheap: just search one feature that matches)
        band = None
        for feat in _district_geo.get("features") or []:
            props = feat.get("properties") or {}
            if str(props.get("NAME_1") or "").strip() == state and str(props.get("NAME_2") or "").strip() == district:
                bbox = _bbox_for_coords((feat.get("geometry") or {}).get("coordinates"))
                clat, _ = _centroid_of_bbox(bbox)
                band = _lat_band(clat)
                break
        band_mean = state_scores.get(band) if band else None
        district_scores[(state, district)] = band_mean if band_mean is not None else global_mean

    return district_scores, district_counts, state_scores


def _classify_scores_to_levels(scores: Dict[Tuple[str, str], float]) -> Dict[Tuple[str, str], str]:
    if not scores:
        return {}
    vals = sorted(scores.values())

    def q(p: float) -> float:
        idx = int(round((len(vals) - 1) * p))
        return vals[max(0, min(len(vals) - 1, idx))]

    red_min = q(0.75)
    yellow_min = q(0.45)

    levels: Dict[Tuple[str, str], str] = {}
    for k, v in scores.items():
        if v >= red_min:
            levels[k] = "high"
        elif v >= yellow_min:
            levels[k] = "medium"
        else:
            levels[k] = "low"
    return levels

def _telegram_ready() -> bool:
    return bool(TELEGRAM_TOKEN and CHAT_ID)


def _send_telegram_message(text: str) -> None:
    if not _telegram_ready():
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": text}
    try:
        requests.post(url, json=payload, timeout=10)
    except requests.RequestException:
        pass

# ------------------------
# ROUTES
# ------------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/crimes", methods=["GET"])
def api_crimes():
    points = []
    for _, row in crime_data.iterrows():
        try:
            points.append(
                {
                    "crime": str(row.get("crime", "")),
                    "lat": float(row["lat"]),
                    "lng": float(row["lng"]),
                }
            )
        except Exception:
            continue
    return jsonify({"points": points})


@app.route("/api/crime_grid", methods=["GET"])
def api_crime_grid():
    try:
        cell_deg = float(request.args.get("cell_deg") or 0.35)
    except ValueError:
        cell_deg = 0.35
    cell_deg = max(0.05, min(2.0, cell_deg))
    return jsonify({"cell_deg": cell_deg, "cells": _compute_crime_grid(cell_deg)})


@app.route("/api/districts", methods=["GET"])
def api_districts():
    """
    Serve real district polygons + computed crime score/risk for each.
    Every district gets some score via centroid-nearest-points + fallbacks.
    """
    if not _district_geo:
        return jsonify({"features": []})

    scores, counts, _ = _district_scores_from_points()
    levels = _classify_scores_to_levels(scores)

    out_feats: List[Dict[str, Any]] = []
    for feat in _district_geo.get("features") or []:
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        state = str(props.get("NAME_1") or "").strip()
        district = str(props.get("NAME_2") or "").strip()
        key = (state, district)
        score = float(scores.get(key, 0.0))
        level = levels.get(key, "low")
        if level == "high":
            color = "#ff2d55"
        elif level == "medium":
            color = "#ffb020"
        else:
            color = "#2ee59d"

        out_props = {
            "state": state,
            "district": district,
            "score": round(score, 3),
            "incidents": int(counts.get(key, 0)),
            "risk_level": level,
            "color": color,
        }
        out_feats.append({"type": "Feature", "properties": out_props, "geometry": geom})

    return jsonify({"type": "FeatureCollection", "features": out_feats})


@app.route("/api/nearby", methods=["GET"])
def api_nearby():
    try:
        lat = float(request.args.get("lat", ""))
        lng = float(request.args.get("lng", ""))
    except ValueError:
        return jsonify({"places": [], "error": "Invalid lat/lng"}), 400

    kinds = (request.args.get("kinds") or "police,hospital").split(",")
    radius_m = int(request.args.get("radius_m") or 2000)
    radius_m = max(250, min(15000, radius_m))

    # Overpass (OpenStreetMap) query: amenity=police/hospital, around radius.
    allow = {"police", "hospital"}
    amenity_filters = "|".join([k.strip() for k in kinds if k.strip() in allow]) or "police|hospital"
    query = f"""
[out:json][timeout:25];
(
  node["amenity"~"^{amenity_filters}$"](around:{radius_m},{lat},{lng});
  way["amenity"~"^{amenity_filters}$"](around:{radius_m},{lat},{lng});
  relation["amenity"~"^{amenity_filters}$"](around:{radius_m},{lat},{lng});
);
out center 30;
"""
    try:
        resp = requests.post(
            "https://overpass-api.de/api/interpreter",
            data=query,
            headers={"Content-Type": "text/plain"},
            timeout=25,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return jsonify({"places": [], "error": "Nearby search unavailable (network/Overpass)."}), 200

    places = []
    for el in data.get("elements", []):
        tags = el.get("tags") or {}
        name = tags.get("name") or tags.get("operator") or "Safe place"
        amenity = tags.get("amenity") or "place"
        if "lat" in el and "lon" in el:
            plat, plng = el["lat"], el["lon"]
        else:
            center = el.get("center") or {}
            plat, plng = center.get("lat"), center.get("lon")
        if plat is None or plng is None:
            continue
        places.append(
            {
                "name": name,
                "type": amenity,
                "lat": float(plat),
                "lng": float(plng),
                "address": tags.get("addr:full")
                or " ".join(
                    [p for p in [tags.get("addr:street"), tags.get("addr:city")] if p]
                )
                or "",
            }
        )
    return jsonify({"places": places})


@app.route("/send_alert", methods=["POST"])
def send_alert():

    data = request.json
    lat = data.get("lat")
    lng = data.get("lng")
    trigger = (data.get("trigger") or "sos").strip()
    contacts = data.get("contacts") or []
    note = (data.get("note") or "").strip()

    if lat is None or lng is None:
        return jsonify({"status": "Missing lat/lng"}), 400

    contact_lines = []
    for c in contacts[:10]:
        name = (c.get("name") or "").strip()
        phone = (c.get("phone") or "").strip()
        if name or phone:
            contact_lines.append(f"- {name} {phone}".strip())

    contact_block = "\n".join(contact_lines)
    if contact_block:
        contact_block = f"\n\nEmergency contacts (from device):\n{contact_block}"

    note_block = f"\n\nNote: {note}" if note else ""

    message = (
        "🚨 WOMEN SAFETY ALERT\n\n"
        f"Trigger: {trigger}\n"
        f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        "Location:\n"
        f"https://maps.google.com/?q={lat},{lng}"
        f"{contact_block}"
        f"{note_block}"
    )

    if not _telegram_ready():
        return jsonify(
            {
                "status": "Alert prepared (Telegram not configured).",
                "telegram_configured": False,
                "message_preview": message,
            }
        )

    _send_telegram_message(message)
    return jsonify({"status": "Alert Sent", "telegram_configured": True})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.json or {}
    msg = (data.get("message") or "").strip()
    lat = data.get("lat")
    lng = data.get("lng")

    m = msg.lower()
    if any(k in m for k in ["sos", "help me", "help", "emergency", "danger"]):
        response = (
            "If you are in immediate danger: press SOS now. "
            "If you can, move toward a crowded/well-lit area and call local emergency services."
        )
        action = "trigger_sos" if ("trigger sos" in m or "send sos" in m) else "none"
    elif "safe" in m and ("place" in m or "near" in m):
        response = "Use Nearby Safe Places to find the closest police stations and hospitals."
        action = "suggest_nearby"
    elif "contact" in m:
        response = "Add 1–3 trusted emergency contacts in the Contacts section."
        action = "suggest_contacts"
    elif "fake call" in m:
        response = "Tap Fake Call to create a believable interruption and exit safely."
        action = "suggest_fake_call"
    elif "siren" in m or "alarm" in m:
        response = "Tap Siren for a loud alarm. Use it in public spaces to draw attention."
        action = "suggest_siren"
    else:
        response = (
            "I can help with SOS, live location sharing, nearby safe places, and quick tools "
            "(siren, strobe, fake call). Tell me what you need right now."
        )
        action = "none"

    if "trigger sos" in m or "send sos" in m:
        action = "trigger_sos"
        response = "Okay—triggering SOS. Please keep location permission ON."

    return jsonify({"response": response, "action": action, "echo": msg, "lat": lat, "lng": lng})


# ------------------------
# RUN
# ------------------------

if __name__ == "__main__":
    app.run(debug=True)