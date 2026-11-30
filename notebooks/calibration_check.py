import joblib
import pandas as pd
from sklearn.metrics import brier_score_loss
from src.build_table import table_path
from src.features import SPLIT_DATE
from src.train import add_zone_code, model_path

pd.set_option("display.width", 200)

for horizon in ["30min", "60min"]:
    table = pd.read_parquet(table_path(horizon))
    test = table[table["window_start"] >= SPLIT_DATE].copy()
    bundle = joblib.load(model_path(horizon))
    test = add_zone_code(test, bundle["zone_code"])
    test["prob"] = bundle["model"].predict_proba(test[bundle["clues"]])[:, 1]

    groups = pd.cut(test["prob"], [0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 1.0])
    check = test.groupby(groups, observed=True).agg(
        snapshots=("prob", "size"),
        model_said=("prob", "mean"),
        really_happened=("price_dropped", "mean"),
    )
    check["gap"] = check["really_happened"] - check["model_said"]

    print(f"\n=== {horizon} model, test months ===")
    print(check.round(3))
    print(f"Brier score: {brier_score_loss(test['price_dropped'], test['prob']):.4f}"
          f"   (always guessing the average would score "
          f"{brier_score_loss(test['price_dropped'], [test['price_dropped'].mean()] * len(test)):.4f})")