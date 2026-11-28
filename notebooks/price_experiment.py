"""What-if experiment: how much better would the model be if it knew tonight's price?

Best-case estimate: the label is measured from the same snapshot price, so this
overstates the benefit a real rider-entered price would give.
"""
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from src.evaluate import score
from src.features import SPLIT_DATE
from src.train import CLUES, MODEL_FILE, TABLE, add_zone_code

pd.set_option("display.width", 200)

table = pd.read_parquet(TABLE)
table["price_vs_usual"] = table["fare_per_mile"] / table["usual_fare_per_mile"]

base = joblib.load(MODEL_FILE)   # your current model, trained without the price
zone_code = base["zone_code"]
train = add_zone_code(table[table["window_start"] < SPLIT_DATE].sample(3_000_000, random_state=42),
                      zone_code)
test = add_zone_code(table[table["window_start"] >= SPLIT_DATE], zone_code)

# A quick look first: how often does the price drop, depending on how far above normal it is?
groups = pd.cut(test["price_vs_usual"], [0, 0.8, 0.95, 1.05, 1.2, 1.5, 100],
                labels=["<0.8", "0.8-0.95", "about normal", "1.05-1.2", "1.2-1.5", "1.5+"])
print("Price now vs. usual -> share where the price really dropped 15%+")
print(test.groupby(groups, observed=True)["price_dropped"].agg(["size", "mean"]).round(3))

WITH_PRICE = CLUES + ["price_vs_usual"]
print("\nTraining the model WITH the price clue (several minutes)...")
with_price = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                            categorical_features=["zone_code"], random_state=42)
with_price.fit(train[WITH_PRICE], train["price_dropped"])

y = test["price_dropped"]
probs = {
    "Current model (no price)": pd.Series(base["model"].predict_proba(test[CLUES])[:, 1], index=test.index),
    "Model WITH price (best case)": pd.Series(with_price.predict_proba(test[WITH_PRICE])[:, 1], index=test.index),
}

results = []
for share in [0.312, 0.098, 0.018]:
    for name, p in probs.items():
        says_wait = (p >= p.quantile(1 - share)).astype(int)
        results.append(score(f"{name}, says wait {share:.0%}", y, says_wait))
print("\n" + pd.DataFrame(results)[["rule", "precision", "recall"]].round(3).to_string(index=False))