"""Download the MTA subway station list and place each station inside its taxi zone."""
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from src.zones import NY_FEET, load_zone_shapes

URL = "https://data.ny.gov/resource/39hk-dx4f.json"
RAW = Path("data/raw/nyc/mta/subway_stations.parquet")
OUT = Path("data/processed/zones")


def download_stations():
    """Get every subway station with its location and the lines that stop there."""
    response = requests.get(URL, params={"$limit": 5000}, timeout=60)
    response.raise_for_status()
    st = pd.DataFrame(response.json())
    st = st[["gtfs_stop_id", "stop_name", "borough", "daytime_routes",
             "gtfs_latitude", "gtfs_longitude"]].copy()
    st["gtfs_latitude"] = pd.to_numeric(st["gtfs_latitude"])
    st["gtfs_longitude"] = pd.to_numeric(st["gtfs_longitude"])
    return st


def place_in_zones(st):
    """Find which taxi zone each station sits in (a point-in-shape check)."""
    points = gpd.GeoDataFrame(
        st, geometry=gpd.points_from_xy(st["gtfs_longitude"], st["gtfs_latitude"]), crs=4326
    ).to_crs(NY_FEET)
    zones = load_zone_shapes()[["LocationID", "geometry"]]
    joined = gpd.sjoin(points, zones, predicate="within", how="left")
    return pd.DataFrame(joined.drop(columns=["geometry", "index_right"]))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    stations = download_stations()
    RAW.parent.mkdir(parents=True, exist_ok=True)
    stations.to_parquet(RAW, index=False)

    placed = place_in_zones(stations)
    zone_lines = (placed.dropna(subset=["LocationID"])
                  .assign(line=lambda d: d["daytime_routes"].str.split())
                  .explode("line")[["LocationID", "line"]]
                  .drop_duplicates())
    zone_lines["LocationID"] = zone_lines["LocationID"].astype(int)

    OUT.mkdir(parents=True, exist_ok=True)
    placed.to_parquet(OUT / "stations_with_zone.parquet", index=False)
    zone_lines.to_parquet(OUT / "zone_lines.parquet", index=False)

    print(f"Stations: {len(stations)}   placed in a zone: {placed['LocationID'].notna().sum()}")
    print(f"Zones with at least one subway station: {zone_lines['LocationID'].nunique()} of 263")
    print(f"Line names in the station list: {sorted(zone_lines['line'].unique())}")

    names = pd.read_csv("data/raw/nyc/tlc/zones/taxi_zone_lookup.csv").set_index("LocationID")["Zone"]
    ev = names[names == "East Village"].index[0]
    print(f"\nLines with a station in the East Village: "
          f"{sorted(zone_lines.loc[zone_lines['LocationID'] == ev, 'line'])}")