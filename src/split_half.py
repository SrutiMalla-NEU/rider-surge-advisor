"""Rebuild snapshots with each one's trips randomly split into two halves, A and B.

Used for the fair price test: half A plays "the price the rider sees", half B is
the starting price for judging a drop, so random odd trips can't affect both sides.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from src.clean import COLS, clean_trips

OUT = Path("data/processed/windows_split")


def make_split_windows(trips, seed, freq="15min"):
    """Assign each trip to half A (0) or B (1) at random, then summarize each half per snapshot."""
    rng = np.random.default_rng(seed)
    trips = trips.assign(window_start=trips["request_datetime"].dt.floor(freq),
                         half=rng.integers(0, 2, len(trips)))
    halves = (trips.groupby(["PULocationID", "window_start", "half"])["fare_per_mile"]
              .agg(["median", "size"]).unstack("half"))
    halves.columns = ["fpm_A", "fpm_B", "trips_A", "trips_B"]
    return halves.reset_index()


def build_month(month):
    """Load one month, clean it, split each snapshot's trips into halves, and save."""
    raw = pd.read_parquet(f"data/raw/nyc/tlc/hvfhv/fhvhv_tripdata_{month}.parquet", columns=COLS)
    seed = int(month.replace("-", ""))   # a different, repeatable coin flip for each month
    windows = make_split_windows(clean_trips(raw), seed=seed)
    OUT.mkdir(parents=True, exist_ok=True)
    windows.to_parquet(OUT / f"windows_split_{month}.parquet", index=False)
    print(f"{month}: {len(windows):,} snapshots")


if __name__ == "__main__":
    months = pd.period_range("2025-01", "2026-09", freq="M").astype(str)
    for month in months:
        if (OUT / f"windows_split_{month}.parquet").exists():
            print(f"Already have {month}")
            continue
        build_month(month)