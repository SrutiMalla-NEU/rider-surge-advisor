"""Task 1: which version of the answer is least noisy? Compare three versions by lift.

lift = precision / how often drops really happen = how many times better than guessing.
"""
import gc

import pandas as pd
from src.build_table import build_table
from src.features import SPLIT_DATE
from src.train import add_zone_code, fit_model

pd.set_option("display.width", 200)

versions = {
    "Current: 15-min, drop at 30 min": dict(),
    "Option A: 30-min snapshots": dict(windows_folder="data/processed/windows_30min"),
    "Option B: 15-min, drop must last (30 & 45 min)": dict(lasting=True),
}

rows = []
for name, settings in versions.items():
    print(f"\n{name}: building the table and training (several minutes)...")
    table = build_table(**settings)
    train_df = table[table["window_start"] < SPLIT_DATE]
    test = table[table["window_start"] >= SPLIT_DATE].copy()

    bundle = fit_model(train_df)
    test = add_zone_code(test, bundle["zone_code"])
    probs = pd.Series(bundle["model"].predict_proba(test[bundle["clues"]])[:, 1], index=test.index)
    base_rate = test["price_dropped"].mean()

    row = {"version": name, "test_rows": len(test), "real_drops": base_rate}
    for share in [0.10, 0.02]:
        top = probs >= probs.quantile(1 - share)
        precision = test.loc[top, "price_dropped"].mean()
        row[f"precision_{share:.0%}"] = precision
        row[f"lift_{share:.0%}"] = precision / base_rate
    rows.append(row)

    del table, train_df, test, probs, bundle   # free memory before the next version
    gc.collect()

print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))