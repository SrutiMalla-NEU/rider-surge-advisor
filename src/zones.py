"""Build the zone map: where each taxi zone is, and which zones are within walking distance."""
from pathlib import Path

import geopandas as gpd
import pandas as pd

ZONES_DIR = Path("data/raw/nyc/tlc/zones")
OUT = Path("data/processed/zones")
NY_FEET = 2263          # New York's map grid, measured in feet (good for distances)
LAT_LON = 4326          # ordinary latitude and longitude (what phones and maps use)
WALK_MPH = 3.0          # typical walking speed
DETOUR = 1.3            # streets aren't straight lines: real walks are about 30% longer
MAX_MILES = 1.5         # keep neighbors up to about a 40-minute walk; the app filters further


def load_zone_shapes():
    """Read the TLC zone shapes and put them on New York's feet-based map grid.

    Uses the unzipped shapefile (.shp, searched in subfolders too), or a Parquet version if present.
    """
    shp = next(ZONES_DIR.rglob("*.shp"), None)
    if shp is not None:
        path, zones = shp, gpd.read_file(shp)
    else:
        path = next(ZONES_DIR.glob("*.parquet"))
        zones = gpd.read_parquet(path)
    print(f"Read {path.name}: {len(zones)} rows, columns: {list(zones.columns)}")

    if zones.crs is None:
        zones = zones.set_crs(NY_FEET)
    zones = zones.to_crs(NY_FEET)
    id_col = next(c for c in zones.columns if c.lower() in ("locationid", "location_id"))
    # Some zones are stored as several pieces (e.g. islands); merge them into one shape per zone
    return zones.dissolve(by=id_col).reset_index().rename(columns={id_col: "LocationID"})


def build_zone_map():
    """Return (zone centers, walking neighbors).

    Walking time = from the center of your zone to the NEAREST EDGE of the other zone,
    because a rider only needs to cross into a zone for its prices to apply.
    """
    zones = load_zone_shapes()
    centers = zones.geometry.centroid
    on_map = centers.to_crs(LAT_LON)
    info = pd.DataFrame({
        "LocationID": zones["LocationID"].astype(int),
        "x_feet": centers.x, "y_feet": centers.y,
        "lat": on_map.y, "lon": on_map.x,
    })

    pairs = []
    for i, zone_id in enumerate(info["LocationID"]):
        edge_miles = zones.geometry.distance(centers.iloc[i]) / 5280   # to each zone's nearest edge
        near = (edge_miles <= MAX_MILES) & (info["LocationID"] != zone_id)
        for other_id, miles in zip(info.loc[near, "LocationID"], edge_miles[near]):
            pairs.append({"LocationID": zone_id, "neighbor_id": other_id,
                          "edge_miles": miles,
                          "walk_minutes": miles * DETOUR / WALK_MPH * 60})
    return info, pd.DataFrame(pairs)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    info, neighbors = build_zone_map()
    OUT.mkdir(parents=True, exist_ok=True)
    info.to_parquet(OUT / "zone_centers.parquet", index=False)
    neighbors.to_parquet(OUT / "zone_neighbors.parquet", index=False)

    names = pd.read_csv(ZONES_DIR / "taxi_zone_lookup.csv").set_index("LocationID")["Zone"]
    within_15 = neighbors[neighbors["walk_minutes"] <= 15]
    print(f"\nZones on the map: {len(info)}")
    print(f"Neighbors within a 15-minute walk, per zone: median "
          f"{within_15.groupby('LocationID').size().median():.0f}")

    east_village = names[names == "East Village"].index[0]
    example = within_15[within_15["LocationID"] == east_village].copy()
    example["neighbor"] = example["neighbor_id"].map(names)
    print("\nWithin a 15-minute walk of the East Village:")
    print(example.sort_values("walk_minutes")[["neighbor", "walk_minutes"]].round(1).to_string(index=False))