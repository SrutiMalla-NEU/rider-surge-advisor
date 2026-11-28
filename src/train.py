"""Train the gradient boosting model for one horizon and save it.

Run with:  python -m src.train 30min
           python -m src.train 60min
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from src.build_table import table_path
from src.features import SPLIT_DATE

CLUES = ["zone_code", "hour", "minute", "day_of_week", "is_weekend",
         "is_holiday", "is_special_night",
         "temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "is_raining",
         "usual_fare_per_mile", "usual_change_30min", "usual_change_60min",
         "major_subway_disruptions", "subway_known"]

# Kept so older notebooks still find the 30-minute files
TABLE = table_path("30min")
MODEL_FILE = Path("models/boosting_h30.joblib")


def model_path(horizon="30min"):
    """Where the model for a given horizon is saved, e.g. models/boosting_h30.joblib."""
    return Path(f"models/boosting_h{horizon.replace('min', '')}.joblib")


def add_zone_code(df, zone_code):
    """Turn zone IDs into category codes; zones outside the busiest 254 share code 254."""
    return df.assign(zone_code=df["PULocationID"].map(zone_code).fillna(254).astype(int))


def fit_model(train_df, sample_size=3_000_000):
    """Train on (a sample of) the given training rows and return everything needed to predict."""
    busiest = train_df["PULocationID"].value_counts().index[:254]
    zone_code = {zone: i for i, zone in enumerate(busiest)}
    n = min(sample_size, len(train_df))
    sample = add_zone_code(train_df.sample(n, random_state=42), zone_code)

    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                           categorical_features=["zone_code"], random_state=42)
    model.fit(sample[CLUES], sample["price_dropped"])
    return {"model": model, "zone_code": zone_code, "clues": CLUES}


def train(horizon="30min"):
    """Train the model for one horizon on the training months (before SPLIT_DATE)."""
    table = pd.read_parquet(table_path(horizon))
    return fit_model(table[table["window_start"] < SPLIT_DATE])


if __name__ == "__main__":
    horizon = sys.argv[1] if len(sys.argv) > 1 else "30min"
    print(f"Training the {horizon} model (several minutes)...")
    bundle = train(horizon)
    out = model_path(horizon)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    print(f"Trees built: {bundle['model'].n_iter_}")
    print(f"Saved model to {out}")