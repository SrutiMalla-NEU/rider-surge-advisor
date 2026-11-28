"""Task 5: do baseball game clues help? Look at stadium zones, then compare the model with and without."""
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from src.build_table import table_path
from src.events import EVENTS_FILE, add_event_features
from src.features import SPLIT_DATE
from src.train import CLUES, add_zone_code, model_path

pd.set_option("display.width", 200)

print("Adding event clues to the 60-minute table...")
table = add_event_features(pd.read_parquet(table_path("60min")))
NEW = ["event_ending_soon_here", "event_just_ended_here",
       "event_ending_soon_nearby", "event_just_ended_nearby"]

# A fair look: stadium zones, same evening hours, game nights vs. other nights
stadium_zones = pd.read_parquet(EVENTS_FILE)["LocationID"].unique()
evening = table[table["PULocationID"].isin(stadium_zones) & table["hour"].between(20, 23)]
print("\nStadium zones, 8 p.m.-midnight: game ending within the hour vs. not")
print(evening.groupby(evening["event_ending_soon_here"].map({1: "game ending soon", 0: "no game ending"}))
      .agg(snapshots=("fare_per_mile", "size"), median_price=("fare_per_mile", "median"),
           rides=("trips", "median"), real_drops=("price_dropped", "mean")).round(3))

saved = joblib.load(model_path("60min"))
zone_code = saved["zone_code"]
train = add_zone_code(table[table["window_start"] < SPLIT_DATE].sample(3_000_000, random_state=42), zone_code)
test = add_zone_code(table[table["window_start"] >= SPLIT_DATE], zone_code)

print("\nTraining the model WITH event clues (several minutes)...")
with_events = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                             categorical_features=["zone_code"], random_state=42)
with_events.fit(train[CLUES + NEW], train["price_dropped"])

probs = {
    "Without (current)": pd.Series(saved["model"].predict_proba(test[CLUES])[:, 1], index=test.index),
    "With game clues": pd.Series(with_events.predict_proba(test[CLUES + NEW])[:, 1], index=test.index),
}
base_rate = test["price_dropped"].mean()
near_game = test[NEW].max(axis=1) == 1
rows = []
for name, p in probs.items():
    row = {"version": name}
    for share in [0.10, 0.02]:
        right = test.loc[p.nlargest(int(len(test) * share)).index, "price_dropped"].mean()
        row[f"right_{share:.0%}"], row[f"lift_{share:.0%}"] = right, right / base_rate
    # How good is each model right around games, where these clues matter most?
    if near_game.any():
        pg = p[near_game]
        n = max(1, int(near_game.sum() * 0.10))
        row["right_near_games_10%"] = test.loc[pg.nlargest(n).index, "price_dropped"].mean()
    rows.append(row)
print(f"\nReal drops in test: {base_rate:.1%}   Test snapshots near a game: {int(near_game.sum()):,}")
print(pd.DataFrame(rows).round(3).to_string(index=False))