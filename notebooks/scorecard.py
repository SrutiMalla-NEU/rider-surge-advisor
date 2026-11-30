"""The final exam: one honest evaluation of the final models on the test months (Apr-Sep 2026)."""
import joblib
import pandas as pd
from sklearn.metrics import brier_score_loss
from src.build_table import table_path
from src.calibrate import honesty_table
from src.features import SPLIT_DATE
from src.train import add_zone_code, model_path

pd.set_option("display.width", 200)
names = pd.read_csv("data/raw/nyc/tlc/zones/taxi_zone_lookup.csv").set_index("LocationID")["Zone"]
nightlife = names[names.isin(["East Village", "Lower East Side", "West Village", "Union Sq"])].index

for horizon in ["30min", "60min"]:
    table = pd.read_parquet(table_path(horizon))
    test = table[table["window_start"] >= SPLIT_DATE].copy()
    bundle = joblib.load(model_path(horizon))
    test["prob"] = bundle["model"].predict_proba(add_zone_code(test, bundle["zone_code"])[bundle["clues"]])[:, 1]
    test["rule"] = -test[f"usual_change_{horizon}"]          # the simple "usually drops" rule
    y, base = test["price_dropped"], test["price_dropped"].mean()

    print(f"\n==================== {horizon} MODEL: FINAL EXAM ====================")
    print(f"Test snapshots: {len(test):,}   Real drops: {base:.1%}")

    rows = []
    for who, col in [("Model", "prob"), ("Simple rule", "rule")]:
        for share in [0.10, 0.02]:
            top = test[col].nlargest(int(len(test) * share)).index
            precision = y.loc[top].mean()
            rows.append({"who": who, "says_wait": f"{share:.0%}", "precision": precision,
                         "lift": precision / base, "recall": y.loc[top].sum() / y.sum()})
    print("\n1. Precision, lift and recall:")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print(f"\n2. Brier score: model {brier_score_loss(y, test['prob']):.4f}, "
          f"no-skill {brier_score_loss(y, [base] * len(y)):.4f}")

    print("\n3. Honesty table:")
    print(honesty_table(test["prob"], y).round(3))

    late = test["hour"].isin([22, 23, 0, 1, 2, 3])
    situations = {"All": pd.Series(True, index=test.index), "Late night": late,
                  "Late night, nightlife zones": late & test["PULocationID"].isin(nightlife),
                  "Holidays": test["is_holiday"] == 1, "Heavy rain": test["precipitation"] >= 0.1}
    rows = []
    for name, mask in situations.items():
        g = test[mask]
        n = max(1, int(len(g) * 0.10))
        rows.append({"situation": name, "snapshots": len(g), "real_drops": g["price_dropped"].mean(),
                     "rule_right": g.nlargest(n, "rule")["price_dropped"].mean(),
                     "model_right": g.nlargest(n, "prob")["price_dropped"].mean()})
    print("\n4. By situation (top 10% in each):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    monthly = test.groupby(test["window_start"].dt.to_period("M")).agg(
        model_average=("prob", "mean"), really_happened=("price_dropped", "mean"))
    monthly["gap"] = monthly["really_happened"] - monthly["model_average"]
    print("\n5. Month by month (drift check):")
    print(monthly.round(3))