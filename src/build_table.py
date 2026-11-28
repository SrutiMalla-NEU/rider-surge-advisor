"""Build the training table: one row per snapshot, with every clue and the answer.

Run with:  python -m src.build_table 30min   (did the price drop within 30 minutes?)
           python -m src.build_table 60min   (did the price drop within 60 minutes?)
"""
import sys
from pathlib import Path

import pandas as pd
from src.labels import WINDOWS_FOLDER, add_future_price, add_label, add_lasting_label, load_all_windows
from src.features import (add_time_features, add_weather, add_holiday_features,
                          add_usual_price, add_subway_features, SPLIT_DATE)

# The clues the model may use. Each one is something the live app will actually know.
FEATURES = [
    "PULocationID",                                  # zone
    "hour", "minute", "day_of_week", "is_weekend",   # time
    "is_holiday", "is_special_night",                # holidays
    "temperature_2m", "precipitation", "snowfall",   # weather
    "wind_speed_10m", "is_raining",
    "usual_fare_per_mile", "usual_change_30min", "usual_change_60min",   # usual price
    "major_subway_disruptions", "subway_known",      # subway
]
LABEL = "price_dropped"
KEEP_FOR_CHECKING = ["window_start", "fare_per_mile", "trips"]   # never given to the model


def table_path(horizon="30min"):
    """Where the training table for a given horizon is saved, e.g. training_table_h30.parquet."""
    return Path(f"data/processed/training_table_h{horizon.replace('min', '')}.parquet")


def build_table(split_date=SPLIT_DATE, windows_folder=WINDOWS_FOLDER, lasting=False, horizon="30min"):
    """Run every step, in order, and return the finished table.

    split_date:     which months the usual prices are learned from (no leakage in backtests)
    windows_folder: which snapshots to use (30-minute by default)
    lasting:        if True, a drop only counts if it lasts (tested, not used)
    horizon:        how far ahead the answer looks: "30min" or "60min"
    """
    snapshots = load_all_windows(windows_folder)
    w = add_label(add_future_price(snapshots, horizon=horizon))
    if lasting:
        w = add_lasting_label(w, source=snapshots)
    w = add_time_features(w)
    w = add_weather(w)
    w = add_holiday_features(w)
    w = add_usual_price(w, split_date=split_date)
    w = add_subway_features(w)
    return w[KEEP_FOR_CHECKING + FEATURES + [LABEL]]


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    horizon = sys.argv[1] if len(sys.argv) > 1 else "30min"

    table = build_table(horizon=horizon)
    out = table_path(horizon)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    is_train = table["window_start"] < SPLIT_DATE
    print(f"Horizon {horizon}: saved {len(table):,} rows to {out}")
    print(f"Training rows: {is_train.sum():,}   Test rows: {(~is_train).sum():,}")
    print(f"Price dropped 15%+:  training {table.loc[is_train, LABEL].mean():.1%},"
          f"  test {table.loc[~is_train, LABEL].mean():.1%}")
    print("\nMissing values per clue (should all be 0):")
    print(table[FEATURES].isna().sum())