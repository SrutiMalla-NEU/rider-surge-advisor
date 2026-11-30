"""Train the gradient boosting model for one horizon and save it.

Run with:  python -m src.train 30min            (evaluation model: training months only)
           python -m src.train 60min
           python -m src.train 30min deploy     (deployment model: ALL months, for the live app)
           python -m src.train 60min deploy
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from src.build_table import build_table, table_path
from src.features import SPLIT_DATE, make_usual_lookup

CLUES = ["zone_code", "hour", "day_of_week", "is_weekend",
         "is_holiday", "is_special_night",
         "temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "is_raining",
         "usual_fare_per_mile", "usual_change_30min", "usual_change_60min"]
# Removed after the ablation study (Nov 29): minute, major_subway_disruptions, subway_known

SETTINGS = dict(max_iter=300, learning_rate=0.1)          # chosen in final tuning (Nov 29)
DEPLOY_SETTINGS = dict(max_iter=1500, learning_rate=0.1)  # all data: allow more trees (learning curve)
DEPLOY_SPLIT = "2026-10-01"                               # usual prices learned from every month

# Kept so older notebooks still find the 30-minute files
TABLE = table_path("30min")
MODEL_FILE = Path("models/boosting_h30.joblib")


def model_path(horizon="30min", deploy=False):
    """Where a model is saved: models/boosting_h30.joblib, or models/final_h30.joblib for deployment."""
    prefix = "final" if deploy else "boosting"
    return Path(f"models/{prefix}_h{horizon.replace('min', '')}.joblib")


def add_zone_code(df, zone_code):
    """Turn zone IDs into category codes; zones outside the busiest 254 share code 254."""
    return df.assign(zone_code=df["PULocationID"].map(zone_code).fillna(254).astype(int))


def fit_model(train_df, sample_size=3_000_000, **settings):
    """Train on (a sample of) the given rows and return everything needed to predict.
    sample_size=None uses every row."""
    settings = settings or SETTINGS
    busiest = train_df["PULocationID"].value_counts().index[:254]
    zone_code = {zone: i for i, zone in enumerate(busiest)}
    rows = train_df if sample_size is None else train_df.sample(min(sample_size, len(train_df)), random_state=42)
    rows = add_zone_code(rows, zone_code)

    model = HistGradientBoostingClassifier(categorical_features=["zone_code"], random_state=42, **settings)
    model.fit(rows[CLUES], rows["price_dropped"])
    return {"model": model, "zone_code": zone_code, "clues": CLUES}


def train(horizon="30min"):
    """Evaluation model: trained on the training months only (before SPLIT_DATE)."""
    table = pd.read_parquet(table_path(horizon))
    return fit_model(table[table["window_start"] < SPLIT_DATE])


def train_deploy(horizon="30min"):
    """Deployment model: every month, all rows, usual prices from every month, lookup saved alongside."""
    table = build_table(split_date=DEPLOY_SPLIT, horizon=horizon)
    bundle = fit_model(table, sample_size=None, **DEPLOY_SETTINGS)
    bundle["usual_lookup"] = make_usual_lookup(table)
    bundle["zone_usual"] = table.groupby("PULocationID")["fare_per_mile"].median()
    bundle["city_usual"] = table["fare_per_mile"].median()
    bundle["info"] = {"horizon": horizon, "trained_on_rows": len(table),
                      "data_from": str(table["window_start"].min()),
                      "data_to": str(table["window_start"].max()),
                      "settings": DEPLOY_SETTINGS, "trees_built": bundle["model"].n_iter_}
    return bundle


if __name__ == "__main__":
    horizon = sys.argv[1] if len(sys.argv) > 1 else "30min"
    deploy = len(sys.argv) > 2 and sys.argv[2] == "deploy"
    print(f"Training the {horizon} {'DEPLOYMENT' if deploy else 'evaluation'} model (several minutes)...")
    bundle = train_deploy(horizon) if deploy else train(horizon)
    out = model_path(horizon, deploy)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    print(f"Trees built: {bundle['model'].n_iter_}")
    if deploy:
        print(f"Info: {bundle['info']}")
    print(f"Saved model to {out}")