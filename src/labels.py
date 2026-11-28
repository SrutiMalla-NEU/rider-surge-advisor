"""Build the label: did the price drop within the horizon?"""
from pathlib import Path

import pandas as pd

MIN_TRIPS = 5
START = "2025-01-01"   # first day of our data range
WINDOWS_FOLDER = "data/processed/windows_30min"   # 30-minute snapshots are now the default


def load_all_windows(folder=WINDOWS_FOLDER):
    """Combine every month's snapshots into one table."""
    files = sorted(Path(folder).glob("windows_*.parquet"))
    w = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    w = w[w["window_start"] >= START]   # drop stray snapshots from before our range
    # Snapshots at month edges can appear in two files; keep the bigger piece
    w = (w.sort_values("trips", ascending=False)
          .drop_duplicates(["PULocationID", "window_start"])
          .sort_values(["PULocationID", "window_start"])
          .reset_index(drop=True))
    return w


def add_future_price(w, horizon="30min", name="future", source=None):
    """Attach the price from the same zone, `horizon` later, to each snapshot.

    New columns are called `{name}_fare_per_mile` and `{name}_trips`.
    `source` is where to look up later prices (defaults to `w` itself).
    """
    source = w if source is None else source
    later = source[["PULocationID", "window_start", "fare_per_mile", "trips"]].copy()
    later["window_start"] = later["window_start"] - pd.Timedelta(horizon)
    later = later.rename(columns={"fare_per_mile": f"{name}_fare_per_mile",
                                  "trips": f"{name}_trips"})
    return w.merge(later, on=["PULocationID", "window_start"], how="inner")


def add_label(w, threshold=0.15, min_trips=MIN_TRIPS):
    """Keep reliable snapshots and mark whether the price dropped by `threshold`."""
    w = w[(w["trips"] >= min_trips) & (w["future_trips"] >= min_trips)].copy()
    w["change"] = w["future_fare_per_mile"] / w["fare_per_mile"] - 1
    w["price_dropped"] = (w["change"] <= -threshold).astype(int)
    return w


def add_lasting_label(w, source, threshold=0.15, min_trips=MIN_TRIPS):
    """Option B (tested, not used): the drop only counts if the price is still lower later."""
    w = add_future_price(w, horizon="45min", name="later", source=source)
    w = w[w["later_trips"] >= min_trips].copy()
    still_lower = (w["later_fare_per_mile"] / w["fare_per_mile"] - 1) <= -threshold
    w["price_dropped"] = ((w["price_dropped"] == 1) & still_lower).astype(int)
    return w