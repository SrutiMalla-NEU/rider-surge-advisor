import pandas as pd
from src.build_table import table_path

pd.set_option("display.width", 200)

table = pd.read_parquet(table_path("60min"), columns=["PULocationID", "fare_per_mile", "price_dropped", "trips"])
zones = pd.read_csv("data/raw/nyc/tlc/zones/taxi_zone_lookup.csv").set_index("LocationID")
with_subway = pd.read_parquet("data/processed/zones/zone_lines.parquet")["LocationID"].unique()

table["borough"] = table["PULocationID"].map(zones["Borough"])
table["subway"] = table["PULocationID"].isin(with_subway).map({True: "has subway", False: "no subway"})

print("Median price per mile, rides per snapshot, and drop rate, by borough and subway access:")
print(table.groupby(["borough", "subway"]).agg(
    zones=("PULocationID", "nunique"),
    median_price=("fare_per_mile", "median"),
    rides_per_snapshot=("trips", "median"),
    drops_60min=("price_dropped", "mean"),
).round(2))