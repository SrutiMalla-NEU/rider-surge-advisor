"""Learning curve: would more data make the model better?

Train the 60-minute model on growing amounts of 2025 data, score each on the practice exam
(validation, Jan-Mar 2026) and on the data it trained on. Test months stay untouched.

Run with:  python -m notebooks.learning_curve
"""
import pandas as pd
from notebooks.tune import VAL_START, fit, score
from src.build_table import table_path
from src.features import SPLIT_DATE
from src.train import CLUES, add_zone_code

pd.set_option("display.width", 200)

table = pd.read_parquet(table_path("60min"))
fit_part = table[table["window_start"] < VAL_START]
busiest = fit_part["PULocationID"].value_counts().index[:254]
zone_code = {zone: i for i, zone in enumerate(busiest)}
pool = add_zone_code(fit_part.sample(frac=1, random_state=42), zone_code)   # shuffled once
val = add_zone_code(table[(table["window_start"] >= VAL_START) & (table["window_start"] < SPLIT_DATE)],
                    zone_code)
print(f"2025 rows available: {len(pool):,}   practice-exam rows: {len(val):,}")

rows = []
for size in [250_000, 500_000, 1_000_000, 2_000_000, len(pool)]:
    train = pool.iloc[:size]          # each bigger sample includes the smaller ones
    print(f"Training on {size:,} rows...")
    model = fit(train, CLUES, max_iter=300, learning_rate=0.1)
    on_train = score(model, CLUES, train.sample(min(300_000, size), random_state=1))
    on_val = score(model, CLUES, val)
    rows.append({"training_rows": size, "trees": model.n_iter_,
                 "train_right_2%": on_train["right_2%"], "val_right_2%": on_val["right_2%"],
                 "val_right_10%": on_val["right_10%"], "val_brier": on_val["brier"]})

curve = pd.DataFrame(rows)
curve["gap_2%"] = curve["train_right_2%"] - curve["val_right_2%"]
print("\n" + curve.round(4).to_string(index=False))