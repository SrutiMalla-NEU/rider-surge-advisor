"""Task 4: do per-zone subway clues help? Compare the 60-minute model with and without them."""
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from src.build_table import table_path
from src.features import SPLIT_DATE, add_zone_subway_features
from src.train import CLUES, add_zone_code, model_path

pd.set_option("display.width", 200)

print("Adding per-zone subway clues to the 60-minute table...")
table = add_zone_subway_features(pd.read_parquet(table_path("60min")))
NEW = ["zone_major_subway_disruptions", "zone_has_subway"]

known_test = table[(table["window_start"] >= SPLIT_DATE) & (table["subway_known"] == 1)]
hit = known_test["zone_major_subway_disruptions"] > 0
print(f"\nTest snapshots (with alert data) where a line in the zone had a major problem: {hit.mean():.1%}")
print("Median price per mile and real drop rate, zone line problem vs. none:")
print(known_test.groupby(hit.map({True: "line problem here", False: "no problem here"}))
      .agg(median_price=("fare_per_mile", "median"), real_drops=("price_dropped", "mean")).round(3))

saved = joblib.load(model_path("60min"))   # current model, without the new clues
zone_code = saved["zone_code"]
train = add_zone_code(table[table["window_start"] < SPLIT_DATE].sample(3_000_000, random_state=42),
                      zone_code)
test = add_zone_code(table[table["window_start"] >= SPLIT_DATE], zone_code)

print("\nTraining the model WITH per-zone subway clues (several minutes)...")
with_zone = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                           categorical_features=["zone_code"], random_state=42)
with_zone.fit(train[CLUES + NEW], train["price_dropped"])

probs = {
    "Without (current)": pd.Series(saved["model"].predict_proba(test[CLUES])[:, 1], index=test.index),
    "With per-zone subway": pd.Series(with_zone.predict_proba(test[CLUES + NEW])[:, 1], index=test.index),
}
base_rate = test["price_dropped"].mean()
rows = []
for name, p in probs.items():
    row = {"version": name}
    for share in [0.10, 0.02]:
        right = test.loc[p.nlargest(int(len(test) * share)).index, "price_dropped"].mean()
        row[f"right_{share:.0%}"], row[f"lift_{share:.0%}"] = right, right / base_rate
    rows.append(row)
print(f"\nReal drops in test: {base_rate:.1%}")
print(pd.DataFrame(rows).round(3).to_string(index=False))