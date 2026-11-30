"""The recommendation engine: one answer for a stranded rider.

Combines the two deployment models (wait 30 / 60 minutes) with the lookups (cabs, other app,
walking), the rules (games, local subway problems, airports, weather, special nights), and
explains the advice in plain words.
"""
import joblib
import pandas as pd
from src.features import add_holiday_features, add_time_features, apply_usual_lookup
from src.train import add_zone_code, model_path

ZONES_FILE = "data/raw/nyc/tlc/zones/taxi_zone_lookup.csv"
CAB_FILE = "data/processed/cabs/cab_lookup.parquet"
APP_FILE = "data/processed/apps/app_lookup.parquet"
NEIGHBORS_FILE = "data/processed/zones/zone_neighbors.parquet"
STATIONS_FILE = "data/processed/zones/stations_with_zone.parquet"
KEYS30 = ["PULocationID", "is_weekend", "slot30"]

# How confident a model must be before the app suggests waiting
WAIT_BARS = {"30min": 0.30, "60min": 0.35}
# Honest wording from the scorecard's honesty table (what really happened at each model level)
HONEST_WORDS = {
    "30min": [(0.5, "about 1 in 2"), (0.4, "about 1 in 3"), (0.3, "about 1 in 4")],
    "60min": [(0.5, "about 1 in 2"), (0.4, "about 2 in 5"), (0.3, "about 1 in 3")],
}
CAB_MIN_PER_30 = 20       # cabs must usually be this plentiful to suggest hailing one
MIN_DOLLARS = 3.0         # an instant option must usually save at least this much
APP_MIN_SAVING = 0.05     # other app usually at least 5% cheaper (checking costs seconds)
WALK_MIN_SAVING = 0.10    # neighbor usually at least 10% cheaper for a similar trip
WALK_MAX_MINUTES = {"clear": 15, "light": 10, "heavy": 5}   # shorter walks in bad weather
DEFAULT_WEATHER = {"temperature_2m": 60.0, "precipitation": 0.0, "snowfall": 0.0, "wind_speed_10m": 8.0}

# Airport advice (TLC fare rules; recheck on the TLC site before launch)
AIRPORT_ADVICE = {
    "JFK Airport": "Use the official taxi line outside your terminal: a yellow cab to Manhattan is a "
                   "flat $70 plus fees (about $75-85 before tolls and tip; $5 more on weekdays 4-8 p.m.). "
                   "Compare that with your app's price.",
    "LaGuardia Airport": "Use the official taxi line outside your terminal: cabs use the meter plus a "
                         "$5 airport surcharge and a $2 pickup fee. Compare that with your app's price.",
}


class Advisor:
    def __init__(self):
        self.models = {h: joblib.load(model_path(h, deploy=True)) for h in ("30min", "60min")}
        self.names = pd.read_csv(ZONES_FILE).set_index("LocationID")["Zone"]
        self.cabs = pd.read_parquet(CAB_FILE).rename(columns={"slot": "slot30"}).set_index(KEYS30)
        self.apps = pd.read_parquet(APP_FILE).rename(columns={"slot": "slot30"}).set_index(KEYS30)
        self.neighbors = pd.read_parquet(NEIGHBORS_FILE)
        self.stations = pd.read_parquet(STATIONS_FILE)
        self.airports = {int(zid): AIRPORT_ADVICE[name] for zid, name in self.names.items()
                         if name in AIRPORT_ADVICE}

    # ---------- the clues for one moment ----------
    def _clue_row(self, zone, when, weather):
        row = pd.DataFrame({"PULocationID": [zone], "window_start": [pd.Timestamp(when).floor("30min")]})
        row = add_holiday_features(add_time_features(row))
        for name, value in weather.items():
            row[name] = value
        row["is_raining"] = int(weather["precipitation"] >= 0.01)
        return row

    def _chances(self, row):
        chances = {}
        for horizon, b in self.models.items():
            r = apply_usual_lookup(row, b["usual_lookup"], b["zone_usual"], b["city_usual"])
            r = add_zone_code(r, b["zone_code"])
            chances[horizon] = float(b["model"].predict_proba(r[b["clues"]])[:, 1][0])
        return chances

    @staticmethod
    def _weather_level(weather):
        if weather["snowfall"] > 0 or weather["precipitation"] >= 0.1:
            return "heavy"
        return "light" if weather["precipitation"] >= 0.01 else "clear"

    # ---------- the options ----------
    def _lookup(self, table, key):
        return table.loc[key] if key in table.index else None

    def _cab(self, key, weather_level):
        r = self._lookup(self.cabs, key)
        if r is None or pd.isna(r["usual_cab_saving"]):
            return None
        per_30 = r["yellow_per_30min"] + r["green_per_30min"]
        if per_30 >= CAB_MIN_PER_30 and r["usual_cab_saving"] >= MIN_DOLLARS:
            text = (f"Hail a cab: at this time, cabs are usually plentiful here (about {per_30:.0f} pickups "
                    f"every 30 minutes) and about ${r['usual_cab_saving']:.0f} cheaper for a typical trip.")
            if weather_level != "clear":
                text += " In this weather, cabs are harder to find, so you may need to wait for one."
            return {"kind": "cab", "saving": float(r["usual_cab_saving"]), "text": text}
        return None

    def _other_app(self, key):
        r = self._lookup(self.apps, key)
        if r is None or r["usual_saving"] < APP_MIN_SAVING:
            return None
        dollars = abs(r["Uber"] - r["Lyft"])
        if dollars < 1:
            return None
        return {"kind": "other_app", "saving": float(dollars),
                "text": f"Check {r['cheaper_app']}: at this time, it's usually about ${dollars:.0f} "
                        f"({r['usual_saving']:.0%}) cheaper here for a typical trip."}

    def _walk(self, key, weather_level):
        zone, is_weekend, slot = key
        here = self._lookup(self.cabs, key)
        if here is None or pd.isna(here["rideshare_price_2to4mi"]):
            return None
        max_minutes = WALK_MAX_MINUTES[weather_level]
        nearby = self.neighbors[(self.neighbors["LocationID"] == zone)
                                & (self.neighbors["walk_minutes"] <= max_minutes)]
        best = None
        for _, n in nearby.iterrows():
            there = self._lookup(self.cabs, (int(n["neighbor_id"]), is_weekend, slot))
            if there is None or pd.isna(there["rideshare_price_2to4mi"]):
                continue
            dollars = here["rideshare_price_2to4mi"] - there["rideshare_price_2to4mi"]
            pct = dollars / here["rideshare_price_2to4mi"]
            if pct >= WALK_MIN_SAVING and dollars >= MIN_DOLLARS and (best is None or dollars > best["saving"]):
                best = {"kind": "walk", "saving": float(dollars),
                        "text": f"Walk about {n['walk_minutes']:.0f} minutes to "
                                f"{self.names.get(int(n['neighbor_id']), 'a nearby area')}: at this time, rides "
                                f"there are usually about ${dollars:.0f} cheaper for a similar trip."}
        return best

    def _wait(self, chances, blocked):
        if blocked:
            return None
        for horizon, label in [("30min", "about 30 minutes"), ("60min", "about an hour")]:
            p = chances[horizon]
            if p >= WAIT_BARS[horizon]:
                words = next((w for level, w in HONEST_WORDS[horizon] if p >= level), "some")
                return {"kind": f"wait_{horizon}", "chance": p,
                        "text": f"Wait {label}: {words} chance the price drops 15% or more. Check again then."}
        return None

    def _subway_info(self, zone, line_down):
        here = self.stations[self.stations["LocationID"] == zone]
        if here.empty:
            return None
        listed = "; ".join(f"{s} ({r})" for s, r in
                           here[["stop_name", "daytime_routes"]].drop_duplicates().head(3).itertuples(index=False))
        status = " (a line here has a major problem right now)" if line_down else ""
        return f"Subway nearby: {listed}{status}"

    # ---------- the answer ----------
    def advise(self, zone, when, weather=None, game_ending_nearby=False, local_line_down=False):
        weather = {**DEFAULT_WEATHER, **(weather or {})}
        t = pd.Timestamp(when).floor("30min")
        key = (zone, int(t.day_of_week >= 5), t.hour * 2 + t.minute // 30)
        row = self._clue_row(zone, when, weather)
        chances = self._chances(row)
        weather_level = self._weather_level(weather)

        notes = []
        if game_ending_nearby:
            notes.append("A game is ending nearby: prices usually stay high for the next hour, so waiting rarely helps.")
        if local_line_down:
            notes.append("The subway line here has a major problem: prices usually stay high, so waiting rarely helps.")
        if row["is_special_night"].iloc[0] == 1:
            notes.append("Tonight is a big night out: savings from a cab, the other app or walking are usually "
                         "much bigger than the typical amounts shown.")
        wait = self._wait(chances, blocked=game_ending_nearby or local_line_down)

        if zone in self.airports:
            main = {"kind": "airport_taxi", "text": self.airports[zone]}
            also = [wait] if wait else []
        else:
            instant = sorted([o for o in (self._cab(key, weather_level), self._other_app(key),
                                          self._walk(key, weather_level)) if o],
                             key=lambda o: o["saving"], reverse=True)
            if instant:
                main, also = instant[0], instant[1:] + ([wait] if wait else [])
            elif wait:
                main, also = wait, []
            elif game_ending_nearby:
                main, also = {"kind": "walk_away",
                              "text": "Walk a few blocks away from the stadium before booking: pickups are faster "
                                      "away from the crowd, or take the subway."}, []
            else:
                main, also = {"kind": "book_now",
                              "text": "Book now: waiting is unlikely to help, and nearby options aren't usually cheaper."}, []

        return {"zone": self.names.get(zone, str(zone)), "time": t, "chances": chances,
                "main": main, "also": also, "notes": notes,
                "subway": self._subway_info(zone, local_line_down)}