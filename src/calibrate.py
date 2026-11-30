"""Calibration: make the model's probabilities honest.

Three periods: train the model (Jan-Dec 2025), learn the "translation" from model numbers to
real rates (Jan-Mar 2026), and test both on months neither has seen (Apr-Sep 2026).

Run with:  python -m src.calibrate
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from src.build_table import table_path
from src.features import SPLIT_DATE
from src.train import add_zone_code, fit_model

CAL_START = "2026-01-01"     # the model trains before this; the translation is learned from here to SPLIT_DATE
GROUPS = [0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 1.0]


def honesty_table(probs, actual):
    """For groups of similar probabilities: what the model said vs. what really happened."""
    groups = pd.cut(probs, GROUPS)
    t = pd.DataFrame({"said": probs, "happened": actual}).groupby(groups, observed=True).agg(
        snapshots=("said", "size"), model_said=("said", "mean"), really_happened=("happened", "mean"))
    t["gap"] = t["really_happened"] - t["model_said"]
    return t


def precision_at(probs, actual, share):
    """How often the price really dropped among the top `share` most confident snapshots."""
    n = int(len(probs) * share)
    return actual.loc[probs.nlargest(n).index].mean()


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for horizon in ["30min", "60min"]:
        table = pd.read_parquet(table_path(horizon))
        fit_part = table[table["window_start"] < CAL_START]
        cal_part = table[(table["window_start"] >= CAL_START) & (table["window_start"] < SPLIT_DATE)]
        test = table[table["window_start"] >= SPLIT_DATE]

        print(f"\n=== {horizon}: training on Jan-Dec 2025 (several minutes)... ===")
        bundle = fit_model(fit_part)
        model, zone_code, clues = bundle["model"], bundle["zone_code"], bundle["clues"]

        def predict(df):
            return pd.Series(model.predict_proba(add_zone_code(df, zone_code)[clues])[:, 1], index=df.index)

        # Learn the translation on Jan-Mar 2026
        translator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        translator.fit(predict(cal_part), cal_part["price_dropped"])

        # Test before and after on Apr-Sep 2026
        y = test["price_dropped"]
        raw = predict(test)
        honest = pd.Series(translator.predict(raw), index=test.index)

        print("\nBEFORE calibration:")
        print(honesty_table(raw, y).round(3))
        print("\nAFTER calibration:")
        print(honesty_table(honest, y).round(3))

        no_skill = brier_score_loss(y, [y.mean()] * len(y))
        print(f"\nBrier score: before {brier_score_loss(y, raw):.4f}, after {brier_score_loss(y, honest):.4f}"
              f"   (no-skill {no_skill:.4f})")
        print(f"Right when saying 'wait' (top 10%): before {precision_at(raw, y, 0.10):.3f}, "
              f"after {precision_at(honest, y, 0.10):.3f}")

        out = Path(f"models/calibrated_h{horizon.replace('min', '')}.joblib")
        joblib.dump({**bundle, "translator": translator}, out)
        print(f"Saved model + translation to {out}")