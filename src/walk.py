"""Walk to a cheaper zone: for every zone and time, which nearby zone (within a 15-minute walk)
is usually cheapest, and does that advice hold up on the test months?

Run with:  python -m src.walk
"""
from pathlib import Path

import pandas as pd
from src.features import SPLIT_DATE
from src.labels import MIN_TRIPS, load_all_windows

NEIGHBORS_FILE = "data/processed/zones/zone_neighbors.parquet"
OUT = Path("data/processed/walk/walk_lookup.parquet")
MAX_WALK = 15            # minutes
KEYS = ["PULocationID", "is_weekend", "slot"]


def add_keys(w):
    """Weekend flag and 30-minute slot of the day (0 = midnight ... 47 = 11:30 p.m.)."""
    t = w["window_start"]
    return w.assign(is_weekend=(t.dt.day_of_week >= 5).astype(int),
                    slot=t.dt.hour * 2 + t.dt.minute // 30)


def build_walk_lookup(windows):
    """From training months only: the usually-cheapest zone within a 15-minute walk."""
    train = windows[windows["window_start"] < SPLIT_DATE]
    usual = train.groupby(KEYS)["fare_per_mile"].median().rename("usual_here").reset_index()

    neighbors = pd.read_parquet(NEIGHBORS_FILE)
    neighbors = neighbors[neighbors["walk_minutes"] <= MAX_WALK][["LocationID", "neighbor_id", "walk_minutes"]]

    pairs = (usual.merge(neighbors, left_on="PULocationID", right_on="LocationID")
             .merge(usual.rename(columns={"PULocationID": "neighbor_id", "usual_here": "usual_there"}),
                    on=["neighbor_id", "is_weekend", "slot"]))
    pairs["usual_saving"] = 1 - pairs["usual_there"] / pairs["usual_here"]
    best = (pairs.sort_values("usual_saving", ascending=False)
            .drop_duplicates(KEYS)[KEYS + ["neighbor_id", "walk_minutes", "usual_saving"]])
    return best


def evaluate(windows, lookup):
    """On test months: when the lookup suggests walking, was the neighbor really cheaper right then?"""
    test = windows[windows["window_start"] >= SPLIT_DATE][KEYS + ["window_start", "fare_per_mile"]]
    now_there = test[["PULocationID", "window_start", "fare_per_mile"]].rename(
        columns={"PULocationID": "neighbor_id", "fare_per_mile": "price_there"})
    t = (test.merge(lookup, on=KEYS)
         .merge(now_there, on=["neighbor_id", "window_start"]))
    t["actual_saving"] = 1 - t["price_there"] / t["fare_per_mile"]

    rows = []
    late = t["slot"].isin([44, 45, 46, 47, 0, 1, 2, 3, 4, 5, 6, 7])   # 10 p.m. to 4 a.m.
    for label, subset in [("All hours", t), ("Late night (10 p.m.-4 a.m.)", t[late])]:
        for cut in [0.10, 0.20]:
            fires = subset["usual_saving"] >= cut
            hits = subset.loc[fires, "actual_saving"]
            rows.append({
                "when": label, "suggest_if_usually_cheaper_by": f"{cut:.0%}",
                "share_of_snapshots": fires.mean(),
                "neighbor_really_10pct_cheaper": (hits >= 0.10).mean(),
                "neighbor_really_cheaper_at_all": (hits > 0).mean(),
                "median_real_saving": hits.median(),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    windows = add_keys(load_all_windows())
    windows = windows[windows["trips"] >= MIN_TRIPS]

    lookup = build_walk_lookup(windows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lookup.to_parquet(OUT, index=False)
    print(f"Saved {len(lookup):,} rows to {OUT}")

    print("\nTest months: when the walk advice fires, how often is it right?")
    print(evaluate(windows, lookup).round(3).to_string(index=False))

    names = pd.read_csv("data/raw/nyc/tlc/zones/taxi_zone_lookup.csv").set_index("LocationID")["Zone"]
    example = lookup[(lookup["is_weekend"] == 1) & (lookup["slot"] == 2)
                     & lookup["PULocationID"].map(names).isin(
                         ["East Village", "Lower East Side", "Times Sq/Theatre District",
                          "Williamsburg (North Side)", "Astoria"])].copy()
    example["from"] = example["PULocationID"].map(names)
    example["walk_to"] = example["neighbor_id"].map(names)
    print("\nWeekend, 1:00-1:30 a.m.: the usually-cheapest zone within a 15-minute walk")
    print(example[["from", "walk_to", "walk_minutes", "usual_saving"]].round(2).to_string(index=False))