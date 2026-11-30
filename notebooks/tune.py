"""Final tuning, part 1: ablation (which clue groups matter) and settings (which model settings work best).

Train on Jan-Dec 2025, compare on the VALIDATION months Jan-Mar 2026.
The test months (Apr-Sep 2026) are NOT used here: they stay untouched for the final honest score.

Run with:  python -m notebooks.tune 60min
"""
import sys

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss
from src.build_table import table_path
from src.features import SPLIT_DATE
from src.train import CLUES, add_zone_code

VAL_START = "2026-01-01"
SAMPLE = 1_500_000

GROUPS = {
    "citywide subway": ["major_subway_disruptions", "subway_known"],
    "weather": ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "is_raining"],
    "holidays": ["is_holiday", "is_special_night"],
    "usual price level": ["usual_fare_per_mile"],
    "usual 30-min change": ["usual_change_30min"],
    "usual 60-min change": ["usual_change_60min"],
    "minute": ["minute"],
    "day": ["day_of_week", "is_weekend"],
    "hour": ["hour"],
    "zone": ["zone_code"],
}

SETTINGS = {
    "current (300 trees, rate 0.1)": dict(max_iter=300, learning_rate=0.1),
    "more trees, slower (1000, rate 0.05)": dict(max_iter=1000, learning_rate=0.05),
    "bigger trees (63 leaves)": dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63),
    "smaller trees (15 leaves)": dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=15),
    "regularized (min 200 per leaf, l2 1.0)": dict(max_iter=300, learning_rate=0.1,
                                                     min_samples_leaf=200, l2_regularization=1.0),
}


def score(model, clues, val):
    """Precision at the top 10% and 2%, and Brier score, on the validation months."""
    p = pd.Series(model.predict_proba(val[clues])[:, 1], index=val.index)
    y = val["price_dropped"]
    top = lambda share: y.loc[p.nlargest(int(len(p) * share)).index].mean()
    return {"right_10%": top(0.10), "right_2%": top(0.02), "brier": brier_score_loss(y, p)}


def fit(train, clues, **settings):
    cat = ["zone_code"] if "zone_code" in clues else None
    model = HistGradientBoostingClassifier(categorical_features=cat, random_state=42, **settings)
    model.fit(train[clues], train["price_dropped"])
    return model


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    horizon = sys.argv[1] if len(sys.argv) > 1 else "60min"
    table = pd.read_parquet(table_path(horizon))

    fit_part = table[table["window_start"] < VAL_START]
    busiest = fit_part["PULocationID"].value_counts().index[:254]
    zone_code = {zone: i for i, zone in enumerate(busiest)}
    train = add_zone_code(fit_part.sample(min(SAMPLE, len(fit_part)), random_state=42), zone_code)
    val = add_zone_code(table[(table["window_start"] >= VAL_START) & (table["window_start"] < SPLIT_DATE)],
                        zone_code)
    print(f"{horizon}: training rows {len(train):,}, validation rows {len(val):,}, "
          f"real drops in validation {val['price_dropped'].mean():.1%}")

    print("\nPART A: ablation (remove one group at a time)")
    base = score(fit(train, CLUES, max_iter=300, learning_rate=0.1), CLUES, val)
    rows = [{"version": "ALL clues", **base}]
    for name, group in GROUPS.items():
        clues = [c for c in CLUES if c not in group]
        print(f"  without {name}...")
        rows.append({"version": f"without {name}", **score(fit(train, clues, max_iter=300, learning_rate=0.1),
                                                           clues, val)})
    ablation = pd.DataFrame(rows)
    for m in ["right_10%", "right_2%"]:
        ablation[f"{m}_change"] = ablation[m] - base[m]
    ablation["brier_change"] = ablation["brier"] - base["brier"]
    print(ablation.round(4).to_string(index=False))

    print("\nPART B: settings (all clues)")
    rows = []
    for name, settings in SETTINGS.items():
        print(f"  {name}...")
        model = fit(train, CLUES, **settings)
        rows.append({"settings": name, "trees_built": model.n_iter_, **score(model, CLUES, val)})
    print(pd.DataFrame(rows).round(4).to_string(index=False))