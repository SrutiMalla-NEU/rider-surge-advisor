import pandas as pd

pd.set_option("display.width", 200)

walk = pd.read_parquet("data/processed/walk/walk_lookup.parquet")
cabs = pd.read_parquet("data/processed/cabs/cab_lookup.parquet")[
    ["PULocationID", "is_weekend", "slot", "rideshare_price_2to4mi"]]

here = cabs.rename(columns={"rideshare_price_2to4mi": "price_here"})
there = cabs.rename(columns={"PULocationID": "neighbor_id", "rideshare_price_2to4mi": "price_there"})
check = (walk.merge(here, on=["PULocationID", "is_weekend", "slot"])
             .merge(there, on=["neighbor_id", "is_weekend", "slot"])
             .dropna(subset=["price_here", "price_there"]))
check["same_length_saving"] = 1 - check["price_there"] / check["price_here"]

print("Walk suggestions: per-mile saving vs. saving on same-length (2-4 mile) trips")
for cut in [0.10, 0.20]:
    s = check[check["usual_saving"] >= cut]
    print(f"\nSuggested when usually {cut:.0%}+ cheaper per mile ({len(s):,} zone-times):")
    print(f"  Typical per-mile saving:           {s['usual_saving'].median():.1%}")
    print(f"  Typical saving, same-length trips: {s['same_length_saving'].median():.1%}")
    print(f"  Still cheaper for same-length trips: {(s['same_length_saving'] > 0).mean():.1%}")