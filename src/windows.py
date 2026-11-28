"""Summarize clean trips into one row per pickup zone per time window.

Run with:  python -m src.windows          (15-minute snapshots, the default)
           python -m src.windows 30min    (30-minute snapshots, saved in their own folder)
"""
import sys
from pathlib import Path

import pandas as pd
from src.clean import COLS, clean_trips


def make_windows(trips, freq="15min"):
    """Group trips by pickup zone and time window, and summarize each group."""
    trips = trips.assign(window_start=trips["request_datetime"].dt.floor(freq))
    return (trips.groupby(["PULocationID", "window_start"])
            .agg(trips=("fare_per_mile", "size"),
                 fare_per_mile=("fare_per_mile", "median"),
                 wait_min=("wait_min", "median"))
            .reset_index())


def folder_for(freq):
    """15-minute snapshots keep the original folder; other sizes get their own."""
    return Path("data/processed/windows" if freq == "15min" else f"data/processed/windows_{freq}")


def build_month(month, freq="15min"):
    """Load one month, clean it, summarize it into windows, and save the result."""
    raw = pd.read_parquet(f"data/raw/nyc/tlc/hvfhv/fhvhv_tripdata_{month}.parquet", columns=COLS)
    windows = make_windows(clean_trips(raw), freq=freq)
    out = folder_for(freq)
    out.mkdir(parents=True, exist_ok=True)
    windows.to_parquet(out / f"windows_{month}.parquet", index=False)
    print(f"{month} ({freq}): {len(windows):,} windows")
    return windows


if __name__ == "__main__":
    freq = sys.argv[1] if len(sys.argv) > 1 else "15min"
    months = pd.period_range("2025-01", "2026-09", freq="M").astype(str)
    for month in months:
        if (folder_for(freq) / f"windows_{month}.parquet").exists():
            print(f"Already have {freq} windows for {month}")
            continue
        build_month(month, freq=freq)