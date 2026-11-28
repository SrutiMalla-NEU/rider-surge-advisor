"""Does a month/season clue help? Compare the 60-minute model with and without it."""
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from src.build_table import table_path
from src.features import SPLIT_DATE
from src.train import CLUES, add_zone_code, model_path

pd.set_option("display.width", 200)

table = pd.read_parquet(table_path("60min"))
table["month"] = table["window_start"].dt.month   # 1 = January ... 12 = December

saved = joblib.load(model_path("60min"))           # the current model, trained without month
zone_code = saved["zone_code"]
train = add_zone_code(table[table["window_start"] < SPLIT_DATE].sample(3_000_000, random_state=42),
                      zone_code)
test = add_zone_code(table[table["window_start"] >= SPLIT_DATE], zone_code)

print("Training the model WITH the month clue (several minutes)...")
with_month = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                            categorical_features=["zone_code"], random_state=42)
with_month.fit(train[CLUES + ["month"]], train["price_dropped"])

probs = {
    "Without month (current)": pd.Series(saved["model"].predict_proba(test[CLUES])[:, 1], index=test.index),
    "With month": pd.Series(with_month.predict_proba(test[CLUES + ["month"]])[:, 1], index=test.index),
}
base_rate = test["price_dropped"].mean()

rows = []
for name, p in probs.items():
    row = {"version": name}
    for share in [0.10, 0.02]:
        right = test.loc[p.nlargest(int(len(test) * share)).index, "price_dropped"].mean()
        row[f"right_{share:.0%}"] = right
        row[f"lift_{share:.0%}"] = right / base_rate
    rows.append(row)

print(f"\nReal drops in test: {base_rate:.1%}")
print(pd.DataFrame(rows).round(3).to_string(index=False))