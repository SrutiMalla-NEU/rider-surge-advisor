"""Task 6: cab availability lookup. For every zone, weekday/weekend and 30-minute slot of the day:
how many cabs usually pick up there, how often at least one does, and typical cab vs. rideshare
prices for a 2-4 mile trip.

Run with:  python -m src.cabs   (reads all months, so it takes a while)
"""
from pathlib import Path

import pandas as pd

MONTHS = pd.period_range("2025-01", "2026-09", freq="M").astype(str)
OUT = Path("data/processed/cabs/cab_lookup.parquet")
TLC = "data/raw/nyc/tlc"
KEYS = ["PULocationID", "is_weekend", "slot"]
FEES = ["tolls", "bcf", "sales_tax", "congestion_surcharge", "airport_fee", "cbd_congestion_fee"]
MIN_TRIPS_FOR_PRICE = 20   # don't report a typical price from fewer trips than this


def add_keys(df, time_col):
    """Weekend flag and 30-minute slot of the day (0 = midnight-12:30 ... 47 = 11:30 p.m.-midnight)."""
    t = df[time_col]
    return df.assign(is_weekend=(t.dt.day_of_week >= 5).astype(int),
                     slot=t.dt.hour * 2 + t.dt.minute // 30,
                     window=t.dt.floor("30min"))


def cab_month(month):
    """One month of yellow + green cab trips, summarized by zone, weekday/weekend and slot."""
    start, end = pd.Timestamp(month), pd.Timestamp(month) + pd.offsets.MonthBegin(1)
    parts = []
    for kind, time_col in [("yellow", "tpep_pickup_datetime"), ("green", "lpep_pickup_datetime")]:
        t = pd.read_parquet(f"{TLC}/{kind}/{kind}_tripdata_{month}.parquet",
                            columns=[time_col, "PULocationID", "trip_distance",
                                     "fare_amount", "total_amount", "tip_amount"])
        t = t[(t["fare_amount"] > 0) & (t["total_amount"] > 0)
              & t["trip_distance"].between(0.1, 100) & ~t["PULocationID"].isin([264, 265])
              & (t[time_col] >= start) & (t[time_col] < end)]
        parts.append(add_keys(t.rename(columns={time_col: "pickup"}), "pickup").assign(kind=kind))
    t = pd.concat(parts, ignore_index=True)

    pickups = t.groupby(KEYS + ["kind"]).size().unstack("kind", fill_value=0)
    windows_any = t.drop_duplicates(["PULocationID", "window"]).groupby(KEYS).size().rename("windows_any")
    mid = t[t["trip_distance"].between(2, 4)]
    price = (mid["total_amount"] - mid["tip_amount"]).groupby([mid[k] for k in KEYS]).agg(["sum", "count"])
    return pickups, windows_any, price.add_prefix("cab_")


def rideshare_month(month):
    """One month of Uber/Lyft 2-4 mile trips: typical total price before tip."""
    start, end = pd.Timestamp(month), pd.Timestamp(month) + pd.offsets.MonthBegin(1)
    r = pd.read_parquet(f"{TLC}/hvfhv/fhvhv_tripdata_{month}.parquet",
                        columns=["request_datetime", "PULocationID", "trip_miles",
                                 "base_passenger_fare", "shared_request_flag"] + FEES)
    r = r[(r["shared_request_flag"] != "Y") & (r["base_passenger_fare"] > 0)
          & r["trip_miles"].between(2, 4) & ~r["PULocationID"].isin([264, 265])
          & (r["request_datetime"] >= start) & (r["request_datetime"] < end)]
    r = add_keys(r, "request_datetime")
    total = r["base_passenger_fare"] + r[FEES].fillna(0).sum(axis=1)
    return total.groupby([r[k] for k in KEYS]).agg(["sum", "count"]).add_prefix("rideshare_")


def build_lookup():
    """Add up every month, then turn totals into per-day averages and typical prices."""
    pickups, windows_any, cab_price, ride_price = [], [], [], []
    for month in MONTHS:
        print(f"Reading {month}...")
        p, w, c = cab_month(month)
        pickups.append(p); windows_any.append(w); cab_price.append(c)
        ride_price.append(rideshare_month(month))

    lookup = pd.concat([
        pd.concat(pickups).groupby(level=KEYS).sum(),
        pd.concat(windows_any).groupby(level=KEYS).sum(),
        pd.concat(cab_price).groupby(level=KEYS).sum(),
        pd.concat(ride_price).groupby(level=KEYS).sum(),
    ], axis=1).fillna(0)

    # Count zeros properly: divide by the number of days, not the number of rows
    days = pd.date_range("2025-01-01", "2026-09-30")
    n_days = pd.Series({1: (days.day_of_week >= 5).sum(), 0: (days.day_of_week < 5).sum()})
    per_day = lookup.index.get_level_values("is_weekend").map(n_days).to_numpy()

    out = pd.DataFrame(index=lookup.index)
    out["yellow_per_30min"] = lookup.get("yellow", 0) / per_day
    out["green_per_30min"] = lookup.get("green", 0) / per_day
    out["chance_any_cab"] = (lookup["windows_any"] / per_day).clip(upper=1)
    out["cab_price_2to4mi"] = (lookup["cab_sum"] / lookup["cab_count"]).where(
        lookup["cab_count"] >= MIN_TRIPS_FOR_PRICE)
    out["rideshare_price_2to4mi"] = (lookup["rideshare_sum"] / lookup["rideshare_count"]).where(
        lookup["rideshare_count"] >= MIN_TRIPS_FOR_PRICE)
    out["usual_cab_saving"] = out["rideshare_price_2to4mi"] - out["cab_price_2to4mi"]
    return out.reset_index()


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    lookup = build_lookup()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lookup.to_parquet(OUT, index=False)
    print(f"\nSaved {len(lookup):,} rows to {OUT}")

    names = pd.read_csv(f"{TLC}/zones/taxi_zone_lookup.csv").set_index("LocationID")["Zone"]
    lookup["zone"] = lookup["PULocationID"].map(names)
    cols = ["zone", "yellow_per_30min", "green_per_30min", "chance_any_cab",
            "cab_price_2to4mi", "rideshare_price_2to4mi", "usual_cab_saving"]

    print("\nWeekend, 1:00-1:30 a.m., selected zones:")
    sample = lookup[(lookup["is_weekend"] == 1) & (lookup["slot"] == 2)
                    & lookup["zone"].isin(["East Village", "Lower East Side", "Times Sq/Theatre District",
                                           "Williamsburg (North Side)", "Astoria", "Jamaica"])]
    print(sample[cols].round(2).to_string(index=False))

    print("\nWeekend, 1:00-1:30 a.m.: zones where a cab is most reliably around:")
    late = lookup[(lookup["is_weekend"] == 1) & (lookup["slot"] == 2)]
    print(late.nlargest(10, "chance_any_cab")[cols].round(2).to_string(index=False))