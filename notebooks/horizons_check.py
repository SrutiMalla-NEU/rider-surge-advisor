"""Task 2: how good are the 30- and 60-minute models, compared with their simple rules?"""
import joblib
import pandas as pd
from src.build_table import table_path
from src.features import SPLIT_DATE
from src.train import add_zone_code, model_path

pd.set_option("display.width", 200)

rows = []
for horizon in ["30min", "60min"]:
    table = pd.read_parquet(table_path(horizon))
    test = table[table["window_start"] >= SPLIT_DATE].copy()
    bundle = joblib.load(model_path(horizon))
    test = add_zone_code(test, bundle["zone_code"])
    probs = pd.Series(bundle["model"].predict_proba(test[bundle["clues"]])[:, 1], index=test.index)
    rule = -test[f"usual_change_{horizon}"]   # the simple rule: bigger usual drop = more likely
    base_rate = test["price_dropped"].mean()

    row = {"horizon": horizon, "test_rows": len(test), "real_drops": base_rate}
    for share in [0.10, 0.02]:
        n = int(len(test) * share)
        model_right = test.loc[probs.nlargest(n).index, "price_dropped"].mean()
        rule_right = test.loc[rule.nlargest(n).index, "price_dropped"].mean()
        row[f"rule_{share:.0%}"] = rule_right
        row[f"model_{share:.0%}"] = model_right
        row[f"model_lift_{share:.0%}"] = model_right / base_rate
    rows.append(row)

print(pd.DataFrame(rows).round(3).to_string(index=False))