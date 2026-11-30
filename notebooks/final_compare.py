"""Last comparison before the final model: reduced clues, three settings, both horizons, on validation."""
import pandas as pd
from notebooks.tune import VAL_START, SAMPLE, score, fit
from src.build_table import table_path
from src.features import SPLIT_DATE
from src.train import CLUES, add_zone_code

pd.set_option("display.width", 200)
FINAL_CLUES = [c for c in CLUES if c not in ("major_subway_disruptions", "subway_known", "minute")]

SETTINGS = {
    "current": dict(max_iter=300, learning_rate=0.1),
    "bigger trees": dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63),
    "bigger + regularized": dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                 min_samples_leaf=200, l2_regularization=1.0),
}

for horizon in ["30min", "60min"]:
    table = pd.read_parquet(table_path(horizon))
    fit_part = table[table["window_start"] < VAL_START]
    busiest = fit_part["PULocationID"].value_counts().index[:254]
    zone_code = {zone: i for i, zone in enumerate(busiest)}
    train = add_zone_code(fit_part.sample(min(SAMPLE, len(fit_part)), random_state=42), zone_code)
    val = add_zone_code(table[(table["window_start"] >= VAL_START) & (table["window_start"] < SPLIT_DATE)],
                        zone_code)

    rows = []
    for name, settings in SETTINGS.items():
        print(f"{horizon}: {name}...")
        model = fit(train, FINAL_CLUES, **settings)
        rows.append({"settings": name, "trees": model.n_iter_, **score(model, FINAL_CLUES, val)})
    print(f"\n=== {horizon}, reduced clues ===")
    print(pd.DataFrame(rows).round(4).to_string(index=False))