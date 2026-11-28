"""Events, starting with baseball: download Yankees and Mets home games and turn them into clues.

Run with:  python -m src.events   (downloads the games and places each stadium in its zone)
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from src.zones import NY_FEET, load_zone_shapes

MLB_URL = "https://statsapi.mlb.com/api/v1/schedule"
TEAMS = {"Yankees": 147, "Mets": 121}
STADIUMS = {"Yankee Stadium": (40.8296, -73.9262), "Citi Field": (40.7571, -73.8458)}
GAME_LENGTH = pd.Timedelta(hours=2, minutes=45)   # estimated: the actual end isn't known in advance
EVENTS_FILE = Path("data/raw/nyc/events/mlb_home_games.parquet")
NEIGHBORS_FILE = "data/processed/zones/zone_neighbors.parquet"
NEARBY_MINUTES = 15


def fetch_home_games(start="2025-01-01", end="2026-09-30"):
    """Scheduled start times of every Yankees and Mets game at their home stadium."""
    rows = []
    for team, team_id in TEAMS.items():
        response = requests.get(MLB_URL, params={"sportId": 1, "teamId": team_id,
                                                 "startDate": start, "endDate": end}, timeout=60)
        response.raise_for_status()
        for day in response.json().get("dates", []):
            for game in day["games"]:
                state = game.get("status", {}).get("detailedState", "")
                if state in ("Postponed", "Cancelled"):
                    continue
                if game["venue"]["name"] in STADIUMS and game["teams"]["home"]["team"]["id"] == team_id:
                    rows.append({"team": team, "venue": game["venue"]["name"], "start_utc": game["gameDate"]})
    games = pd.DataFrame(rows).drop_duplicates()
    # The feed gives UTC times; convert to New York time to match the trip data
    games["start"] = (pd.to_datetime(games["start_utc"], utc=True)
                      .dt.tz_convert("America/New_York").dt.tz_localize(None))
    return games


def stadium_zones():
    """Which taxi zone each stadium sits in."""
    names = list(STADIUMS)
    points = gpd.GeoDataFrame({"venue": names},
                              geometry=gpd.points_from_xy([STADIUMS[n][1] for n in names],
                                                          [STADIUMS[n][0] for n in names]),
                              crs=4326).to_crs(NY_FEET)
    zones = load_zone_shapes()[["LocationID", "geometry"]]
    joined = gpd.sjoin(points, zones, predicate="within", how="left")
    return dict(zip(joined["venue"], joined["LocationID"].astype(int)))


def event_flags(games):
    """For every 15-minute slot near the end of each game: is it ending soon, or did it just end?

    A snapshot starting at time t is "ending soon" if the game's estimated end falls within
    the next hour after t, and "just ended" if it fell within the hour before t.
    """
    rows = []
    for zone, start in zip(games["LocationID"], games["start"]):
        end = start + GAME_LENGTH
        hour = pd.Timedelta(hours=1)
        soon = pd.date_range((end - hour).ceil("15min"), end.floor("15min"), freq="15min")
        after = pd.date_range(end.ceil("15min"), (end + hour).floor("15min"), freq="15min")
        rows += [(zone, t, "ending_soon") for t in soon if t <= end and t > end - hour]
        rows += [(zone, t, "just_ended") for t in after if t > end and t <= end + hour]
    return pd.DataFrame(rows, columns=["LocationID", "window_start", "kind"])


def _pivot(flags, zone_col, suffix):
    """Turn flag rows into one row per (zone, time) with 0/1 columns."""
    return (flags.assign(value=1)
            .pivot_table(index=[zone_col, "window_start"], columns="kind", values="value",
                         aggfunc="max", fill_value=0)
            .add_prefix("event_").add_suffix(f"_{suffix}")
            .reset_index().rename(columns={zone_col: "PULocationID"}))


def add_event_features(w, events_file=EVENTS_FILE):
    """Add 0/1 clues: a game ending soon / just ended, in this zone or within a 15-minute walk."""
    games = pd.read_parquet(events_file)
    flags = event_flags(games)

    here = _pivot(flags, "LocationID", "here")
    neighbors = pd.read_parquet(NEIGHBORS_FILE)
    neighbors = neighbors[neighbors["walk_minutes"] <= NEARBY_MINUTES]
    nearby_flags = flags.merge(neighbors[["LocationID", "neighbor_id"]], on="LocationID")
    nearby = _pivot(nearby_flags, "neighbor_id", "nearby")

    for part in (here, nearby):
        w = w.merge(part, on=["PULocationID", "window_start"], how="left")
    cols = [c for c in w.columns if c.startswith("event_")]
    w[cols] = w[cols].fillna(0).astype(int)
    for c in ["event_ending_soon_here", "event_just_ended_here",
              "event_ending_soon_nearby", "event_just_ended_nearby"]:
        if c not in w.columns:
            w[c] = 0
    return w


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    games = fetch_home_games()
    zones = stadium_zones()
    games["LocationID"] = games["venue"].map(zones)
    EVENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    games.to_parquet(EVENTS_FILE, index=False)

    names = pd.read_csv("data/raw/nyc/tlc/zones/taxi_zone_lookup.csv").set_index("LocationID")["Zone"]
    print(f"Home games saved: {len(games)}")
    print(games.groupby("venue").agg(games=("start", "size"), first=("start", "min"), last=("start", "max")))
    print("\nStadium zones:", {v: f"{z} ({names.get(z)})" for v, z in zones.items()})
    print("\nTypical start hours:")
    print(games["start"].dt.hour.value_counts().sort_index())