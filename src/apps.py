"""Try the other app: is Uber or Lyft usually cheaper for the same kind of trip, by zone and time?
And does that advice hold up on the test months?

Run with:  python -m src.apps   (first run reads every month, so it takes a while)
"""
from pathlib import Path

import pandas as pd
from src.features import SPLIT_DATE

MONTHS = pd.period_range("2025-01", "2026-09", freq="M").astype(str)
APP_WINDOWS = Path("data/processed/app_windows")
OUT = Path("data/processed/apps/app_lookup.parquet")
APPS = {"HV0003": "Uber", "HV0005": "Lyft"}
FEES = ["tolls", "bcf", "sales_tax", "congestion_surcharge", "airport_fee", "cbd_congestion_fee"]
KEYS = ["PULocationID", "is_weekend", "slot"]
MIN_RIDES = 3     # each app needs at least this many 2-4 mile rides in a window to compare


def app_month(month):
    """One month: typical total price (before tip) of 2-4 mile rides, per zone, 30-minute window and app."""
    start, end = pd.Timestamp(month), pd.Timestamp(month) + pd.offsets.MonthBegin(1)
    r = pd.read_parquet(f"data/raw/nyc/tlc/hvfhv/fhvhv_tripdata_{month}.parquet",
                        columns=["hvfhs_license_num", "request_datetime", "PULocationID", "trip_miles",
                                 "base_passenger_fare", "shared_request_flag"] + FEES)
    r = r[r["hvfhs_license_num"].isin(APPS) & (r["shared_request_flag"] != "Y")
          & (r["base_passenger_fare"] > 0) & r["trip_miles"].between(2, 4)
          & ~r["PULocationID"].isin([264, 265])
          & (r["request_datetime"] >= start) & (r["request_datetime"] < end)]
    r = r.assign(app=r["hvfhs_license_num"].map(APPS),
                 total=r["base_passenger_fare"] + r[FEES].fillna(0).sum(axis=1),
                 window_start=r["request_datetime"].dt.floor("30min"))
    return (r.groupby(["PULocationID", "window_start", "app"])["total"]
            .agg(price="median", rides="size").reset_index())


def build_app_windows():
    """Save one file per month (skipping months already done)."""
    APP_WINDOWS.mkdir(parents=True, exist_ok=True)
    for month in MONTHS:
        path = APP_WINDOWS / f"app_windows_{month}.parquet"
        if path.exists():
            print(f"Already have {month}")
            continue
        print(f"Reading {month}...")
        app_month(month).to_parquet(path, index=False)


def load_side_by_side():
    """Uber and Lyft prices side by side, only where both apps had enough rides."""
    w = pd.concat([pd.read_parquet(p) for p in sorted(APP_WINDOWS.glob("*.parquet"))], ignore_index=True)
    w = w[w["rides"] >= MIN_RIDES]
    both = w.pivot_table(index=["PULocationID", "window_start"], columns="app",
                         values="price").dropna().reset_index()
    t = both["window_start"]
    return both.assign(is_weekend=(t.dt.day_of_week >= 5).astype(int),
                       slot=t.dt.hour * 2 + t.dt.minute // 30)


def build_lookup(both):
    """From training months: which app is usually cheaper, and by how much."""
    train = both[both["window_start"] < SPLIT_DATE]
    usual = train.groupby(KEYS)[["Uber", "Lyft"]].median()
    usual["cheaper_app"] = usual[["Uber", "Lyft"]].idxmin(axis=1)
    usual["usual_saving"] = 1 - usual[["Uber", "Lyft"]].min(axis=1) / usual[["Uber", "Lyft"]].max(axis=1)
    usual["windows_seen"] = train.groupby(KEYS).size()
    return usual.reset_index()


def evaluate(both, lookup):
    """On test months: when the lookup says the other app is usually cheaper, was it really?"""
    test = both[both["window_start"] >= SPLIT_DATE].merge(
        lookup[KEYS + ["cheaper_app", "usual_saving"]], on=KEYS)
    suggested = test.apply(lambda r: r[r["cheaper_app"]], axis=1)
    other = test.apply(lambda r: r["Lyft" if r["cheaper_app"] == "Uber" else "Uber"], axis=1)
    test["real_saving"] = 1 - suggested / other

    rows = []
    late = test["slot"].isin([44, 45, 46, 47, 0, 1, 2, 3, 4, 5, 6, 7])
    for label, subset in [("All hours", test), ("Late night (10 p.m.-4 a.m.)", test[late])]:
        for cut in [0.05, 0.10]:
            fires = subset["usual_saving"] >= cut
            hits = subset.loc[fires, "real_saving"]
            rows.append({"when": label, "suggest_if_usually_cheaper_by": f"{cut:.0%}",
                         "share_of_windows": fires.mean(),
                         "really_cheaper": (hits > 0).mean(),
                         "really_5pct_cheaper": (hits >= 0.05).mean(),
                         "median_real_saving": hits.median()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    build_app_windows()
    both = load_side_by_side()
    lookup = build_lookup(both)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lookup.to_parquet(OUT, index=False)
    print(f"\nWindows where both apps had {MIN_RIDES}+ rides of 2-4 miles: {len(both):,}")
    print(f"Saved {len(lookup):,} rows to {OUT}")

    print("\nWhich app is usually cheaper (share of zone-times)?")
    print(lookup["cheaper_app"].value_counts(normalize=True).round(3))

    print("\nTest months: when the 'try the other app' advice fires, how often is it right?")
    print(evaluate(both, lookup).round(3).to_string(index=False))

    names = pd.read_csv("data/raw/nyc/tlc/zones/taxi_zone_lookup.csv").set_index("LocationID")["Zone"]
    ex = lookup[(lookup["is_weekend"] == 1) & (lookup["slot"] == 2)].copy()
    ex["zone"] = ex["PULocationID"].map(names)
    ex = ex[ex["zone"].isin(["East Village", "Lower East Side", "Times Sq/Theatre District",
                             "Williamsburg (North Side)", "Astoria"])]
    print("\nWeekend, 1:00-1:30 a.m.: usual price of a 2-4 mile ride")
    print(ex[["zone", "Uber", "Lyft", "cheaper_app", "usual_saving"]].round(2).to_string(index=False))