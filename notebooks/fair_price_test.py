"""Fair price test: does knowing tonight's price really help, once shared noise is removed?

Half A of each snapshot's trips = "the price the rider sees" (the new clue).
Half B = the starting price for judging whether the price dropped 30 minutes later.
"""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from src.evaluate import score
from src.features import SPLIT_DATE
from src.labels import MIN_TRIPS, add_future_price, load_all_windows
from src.train import CLUES, TABLE, add_zone_code

pd.set_option("display.width", 200)
KEYS = ["PULocationID", "window_start"]

print("Loading split snapshots, future prices and clues...")
split = pd.concat([pd.read_parquet(f) for f in
                   sorted(Path("data/processed/windows_split").glob("*.parquet"))], ignore_index=True)
split = split[split["window_start"] >= "2025-01-01"].drop_duplicates(KEYS)
future = add_future_price(load_all_windows())[KEYS + ["future_fare_per_mile", "future_trips"]]
clues = pd.read_parquet(TABLE, columns=KEYS + [c for c in CLUES if c != "zone_code"])

df = clues.merge(split, on=KEYS).merge(future, on=KEYS)
df = df[(df["trips_A"] >= MIN_TRIPS) & (df["trips_B"] >= MIN_TRIPS) & (df["future_trips"] >= MIN_TRIPS)]
df["fair_dropped"] = (df["future_fare_per_mile"] / df["fpm_B"] - 1 <= -0.15).astype(int)
df["price_vs_usual_A"] = df["fpm_A"] / df["usual_fare_per_mile"]

train_all = df[df["window_start"] < SPLIT_DATE]
test = df[df["window_start"] >= SPLIT_DATE].copy()
busiest = train_all["PULocationID"].value_counts().index[:254]
zone_code = {zone: i for i, zone in enumerate(busiest)}
train = add_zone_code(train_all.sample(min(3_000_000, len(train_all)), random_state=42), zone_code)
test = add_zone_code(test, zone_code)
print(f"Training rows used: {len(train):,}   Test rows: {len(test):,}   "
      f"Fair drops in test: {test['fair_dropped'].mean():.1%}")

groups = pd.cut(test["price_vs_usual_A"], [0, 0.8, 0.95, 1.05, 1.2, 1.5, 100],
                labels=["<0.8", "0.8-0.95", "about normal", "1.05-1.2", "1.2-1.5", "1.5+"])
print("\nRider's price vs. usual -> share where the price really dropped 15%+ (fair)")
print(test.groupby(groups, observed=True)["fair_dropped"].agg(["size", "mean"]).round(3))


def fit(clue_list):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                           categorical_features=["zone_code"], random_state=42)
    model.fit(train[clue_list], train["fair_dropped"])
    return pd.Series(model.predict_proba(test[clue_list])[:, 1], index=test.index)


print("\nTraining both models (several minutes each)...")
probs = {
    "Without price": fit(CLUES),
    "WITH rider's price (fair)": fit(CLUES + ["price_vs_usual_A"]),
}

results = []
for share in [0.30, 0.10, 0.02]:
    for name, p in probs.items():
        says_wait = (p >= p.quantile(1 - share)).astype(int)
        results.append(score(f"{name}, says wait {share:.0%}", test["fair_dropped"], says_wait))
print("\n" + pd.DataFrame(results)[["rule", "precision", "recall"]].round(3).to_string(index=False))