"""Backtest: train on Jan-Sep 2025, test on Oct 2025 - New Year's Day 2026,
so the model can be judged on Halloween and the other special nights."""
import pandas as pd
from src.build_table import build_table
from src.evaluate import compare_situations
from src.train import add_zone_code, fit_model

pd.set_option("display.width", 200)

BT_SPLIT = "2025-10-01"   # train before this date
BT_END = "2026-01-02"     # test up to here (includes New Year's Eve night)

print("Rebuilding the table with usual prices learned from Jan-Sep 2025 only (several minutes)...")
table = build_table(split_date=BT_SPLIT)
train_df = table[table["window_start"] < BT_SPLIT]
test = table[(table["window_start"] >= BT_SPLIT) & (table["window_start"] < BT_END)].copy()
print(f"Training rows: {len(train_df):,}   Test rows: {len(test):,}")

print("Training the backtest model (several minutes)...")
bundle = fit_model(train_df)
test = add_zone_code(test, bundle["zone_code"])
test["prob"] = bundle["model"].predict_proba(test[bundle["clues"]])[:, 1]


def night(evening):
    """Snapshots from 6 p.m. on `evening` until 6 a.m. the next morning."""
    start = pd.Timestamp(evening) + pd.Timedelta(hours=18)
    return (test["window_start"] >= start) & (test["window_start"] < start + pd.Timedelta(hours=12))


zone_names = pd.read_csv("data/raw/nyc/tlc/zones/taxi_zone_lookup.csv").set_index("LocationID")["Zone"]
nightlife = zone_names[zone_names.isin(["East Village", "Lower East Side",
                                        "West Village", "Union Sq"])].index
late = test["hour"].isin([22, 23, 0, 1, 2, 3])

situations = {
    "All test snapshots": pd.Series(True, index=test.index),
    "Late night (10 p.m.-4 a.m.)": late,
    "Late night, nightlife zones": late & test["PULocationID"].isin(nightlife),
    "All special nights": test["is_special_night"] == 1,
    "Special nights, late": (test["is_special_night"] == 1) & late,
    "Halloween night (Oct 31)": night("2025-10-31"),
    "Night before Thanksgiving (Nov 26)": night("2025-11-26"),
    "Christmas Eve (Dec 24)": night("2025-12-24"),
    "New Year's Eve (Dec 31)": night("2025-12-31"),
}

print("\n" + compare_situations(test, situations).round(3).to_string(index=False))