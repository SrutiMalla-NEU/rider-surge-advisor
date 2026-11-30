"""Try the recommendation engine on a few realistic situations."""
import pandas as pd
from src.recommend import Advisor

advisor = Advisor()
names = pd.read_csv("data/raw/nyc/tlc/zones/taxi_zone_lookup.csv")


def zone_id(name):
    return int(names.loc[names["Zone"] == name, "LocationID"].iloc[0])


scenarios = [
    ("Halloween 2026, 1 a.m.", "East Village", "2026-11-01 01:10", {}, {}),
    ("Saturday 1 a.m.", "Astoria", "2026-11-07 01:05", {}, {}),
    ("Rainy weekday evening rush", "Times Sq/Theatre District", "2026-11-11 18:15",
     {"precipitation": 0.25, "temperature_2m": 48}, {}),
    ("Game just ending at Yankee Stadium", "West Concourse", "2026-09-25 22:00", {},
     {"game_ending_nearby": True}),
    ("Monday afternoon at JFK", "JFK Airport", "2026-11-09 16:20", {}, {}),
    ("Friday night at LaGuardia", "LaGuardia Airport", "2026-11-13 21:40", {}, {}),
    ("Late night, local subway line down", "Williamsburg (North Side)", "2026-11-14 00:40", {},
     {"local_line_down": True}),
]

for title, zone, when, weather, flags in scenarios:
    a = advisor.advise(zone_id(zone), when, weather=weather, **flags)
    print(f"\n=== {title}: {a['zone']}, {a['time']:%a %b %d, %I:%M %p} ===")
    print(f"(Model chances of a 15%+ drop: 30 min {a['chances']['30min']:.0%}, "
          f"60 min {a['chances']['60min']:.0%})")
    for note in a["notes"]:
        print(f"Note: {note}")
    print(f"MAIN ADVICE: {a['main']['text']}")
    for option in a["also"]:
        print(f"  Also: {option['text']}")
    if a["subway"]:
        print(f"  {a['subway']}")