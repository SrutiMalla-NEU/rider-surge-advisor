"""The front door to the ML work: one function the backend calls.

    get_advice(lat, lon)                       -> advice for a rider at that spot, right now
    get_advice(lat, lon, when="2026-11-01 01:10", weather={...})

Try it from the terminal:
    python -m src.predict 40.7265 -73.9815              (East Village, now)
    python -m src.predict 40.7265 -73.9815 "2026-11-01 01:10"
"""
import json
import sys

import geopandas as gpd
import pandas as pd
from src.recommend import HONEST_WORDS, WAIT_BARS, Advisor
from src.zones import LAT_LON, load_zone_shapes

NYC_TIME = "America/New_York"
_advisor = None   # loaded once, the first time it's needed
_zones = None


def _load():
    """Load the models, lookups and zone shapes once, then reuse them for every rider."""
    global _advisor, _zones
    if _advisor is None:
        _advisor = Advisor()
        _zones = load_zone_shapes()[["LocationID", "geometry"]].to_crs(LAT_LON)
    return _advisor, _zones


def zone_at(lat, lon):
    """Which taxi zone a phone location falls in, or None if it's outside New York City."""
    _, zones = _load()
    point = gpd.GeoDataFrame(geometry=gpd.points_from_xy([lon], [lat]), crs=LAT_LON)
    hit = gpd.sjoin(point, zones, predicate="within", how="left")["LocationID"].iloc[0]
    return None if pd.isna(hit) else int(hit)


def chance_words(horizon, p):
    """Honest wording for a model's chance (no raw percentages shown to riders)."""
    if p < WAIT_BARS[horizon]:
        return "unlikely"
    return next((w for level, w in HONEST_WORDS[horizon] if p >= level), "some chance")


def _clean(option):
    """Keep only what the app needs, as plain JSON-friendly values."""
    return {"type": option["kind"], "text": option["text"],
            **({"usual_saving_dollars": round(float(option["saving"]), 2)} if "saving" in option else {})}


def get_advice(lat, lon, when=None, weather=None, game_ending_nearby=False, local_line_down=False):
    """Advice for a rider at (lat, lon). `when` defaults to now in New York; `weather` to mild and dry."""
    advisor, _ = _load()
    when = pd.Timestamp(when) if when else pd.Timestamp.now(tz=NYC_TIME).tz_localize(None)
    zone = zone_at(lat, lon)
    if zone is None:
        return {"ok": False, "message": "This location is outside New York City, which the app covers for now."}

    a = advisor.advise(zone, when, weather=weather,
                       game_ending_nearby=game_ending_nearby, local_line_down=local_line_down)
    return {
        "ok": True,
        "zone": a["zone"],
        "zone_id": zone,
        "time": a["time"].isoformat(),
        "advice": _clean(a["main"]),
        "other_options": [_clean(o) for o in a["also"]],
        "notes": a["notes"],
        "subway": a["subway"],
        "chance_price_drops": {"within_30_min": chance_words("30min", a["chances"]["30min"]),
                               "within_60_min": chance_words("60min", a["chances"]["60min"])},
    }


if __name__ == "__main__":
    lat, lon = float(sys.argv[1]), float(sys.argv[2])
    when = sys.argv[3] if len(sys.argv) > 3 else None
    print(json.dumps(get_advice(lat, lon, when), indent=2))