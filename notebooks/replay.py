"""Replay the test months (Apr-Sep 2026): if riders had followed the "wait" advice, what would
have happened? Compares three ways of combining the 30- and 60-minute models.
Uses the EVALUATION models (trained on earlier months only), so the replay stays honest.

Run with:  python -m notebooks.replay
"""
import joblib
import pandas as pd
from src.build_table import table_path
from src.features import SPLIT_DATE
from src.labels import add_future_price, load_all_windows
from src.recommend import WAIT_BARS
from src.train import add_zone_code, model_path

pd.set_option("display.width", 200)
KEYS = ["PULocationID", "window_start"]

# Test snapshots that have both answers (30 and 60 minutes)
parts = {}
for h in ["30min", "60min"]:
    t = pd.read_parquet(table_path(h))
    t = t[t["window_start"] >= SPLIT_DATE].copy()
    bundle = joblib.load(model_path(h))
    t[f"p{h[:2]}"] = bundle["model"].predict_proba(add_zone_code(t, bundle["zone_code"])[bundle["clues"]])[:, 1]
    parts[h] = t.rename(columns={"price_dropped": f"dropped{h[:2]}"})
test = parts["30min"][KEYS + ["hour", "p30", "dropped30"]].merge(
    parts["60min"][KEYS + ["p60", "dropped60"]], on=KEYS)

# The real price changes, 30 and 60 minutes later
snaps = load_all_windows()
snaps = snaps[snaps["window_start"] >= SPLIT_DATE]
for minutes in (30, 60):
    later = add_future_price(snaps, horizon=f"{minutes}min", name=f"f{minutes}")
    later[f"change{minutes}"] = later[f"f{minutes}_fare_per_mile"] / later["fare_per_mile"] - 1
    test = test.merge(later[KEYS + [f"change{minutes}"]], on=KEYS)
print(f"Test snapshots with both answers: {len(test):,}")

b30, b60 = WAIT_BARS["30min"], WAIT_BARS["60min"]
strategies = {
    "A: 30 first (the plan)": lambda d: (d["p30"] >= b30).map({True: 30, False: 0})
        .where(d["p30"] >= b30, (d["p60"] >= b60) * 60),
    "B: best of both": lambda d: ((d["p60"] >= b60) & (d["p60"] - d["p30"] >= 0.15)).map({True: 60, False: 0})
        .where((d["p60"] >= b60) & (d["p60"] - d["p30"] >= 0.15),
               (d["p30"] >= b30) * 30 + ((d["p30"] < b30) & (d["p60"] >= b60)) * 60),
    "C: 60 only": lambda d: (d["p60"] >= b60) * 60,
}


def summarize(d, name, choose):
    wait = choose(d)
    waited = d[wait > 0]
    w = wait[wait > 0]
    paid_off = ((w == 30) & (waited["dropped30"] == 1)) | ((w == 60) & (waited["dropped60"] == 1))
    change = waited["change30"].where(w == 30, waited["change60"])
    return {"strategy": name, "says_wait": (wait > 0).mean(), "paid_off": paid_off.mean(),
            "typical_change": change.median(), "backfired_10%_up": (change >= 0.10).mean(),
            "avg_wait_min": w.mean(), "share_wait_30": (w == 30).mean()}


late = test["hour"].isin([22, 23, 0, 1, 2, 3])
for label, subset in [("All hours", test), ("Late night (10 p.m.-4 a.m.)", test[late])]:
    rows = [summarize(subset, name, f) for name, f in strategies.items()]
    print(f"\n=== {label} ===")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\nFor comparison, without the app: any snapshot, waiting 30 / 60 minutes paid off "
      f"{test['dropped30'].mean():.1%} / {test['dropped60'].mean():.1%} of the time.")