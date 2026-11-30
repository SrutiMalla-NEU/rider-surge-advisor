import joblib
import pandas as pd
from src.build_table import table_path
from src.calibrate import CAL_START, honesty_table
from src.features import SPLIT_DATE
from src.train import add_zone_code

pd.set_option("display.width", 200)

table = pd.read_parquet(table_path("60min"))
bundle = joblib.load("models/calibrated_h60.joblib")
data = add_zone_code(table, bundle["zone_code"])
table["raw"] = bundle["model"].predict_proba(data[bundle["clues"]])[:, 1]
table["corrected"] = bundle["translator"].predict(table["raw"])

# Check 1: is the correction honest on the months it learned from?
cal = table[(table["window_start"] >= CAL_START) & (table["window_start"] < SPLIT_DATE)]
print("CHECK 1: Jan-Mar 2026 (where the correction was learned)")
print("Before correction:")
print(honesty_table(cal["raw"], cal["price_dropped"]).round(3))
print("After correction (gaps should be close to 0 if the code works):")
print(honesty_table(cal["corrected"], cal["price_dropped"]).round(3))

# Check 2: month by month, what the model predicts vs. what really happened
print("\nCHECK 2: month by month")
monthly = table.groupby(table["window_start"].dt.to_period("M")).agg(
    model_average=("raw", "mean"), really_happened=("price_dropped", "mean"))
monthly["gap"] = monthly["really_happened"] - monthly["model_average"]
print(monthly.round(3))