"""Add clues (features) to each snapshot."""
from datetime import timedelta

import holidays
import pandas as pd

WEATHER_FILE = "data/raw/nyc/weather/weather_nyc_hourly.parquet"
ALERTS_FILE = "data/raw/nyc/mta/service_alerts.parquet"
ZONE_LINES_FILE = "data/processed/zones/zone_lines.parquet"
YEARS = [2024, 2025, 2026]
US_HOLIDAYS = holidays.US(state="NY", years=YEARS)
SPLIT_DATE = "2026-04-01"   # training before this date, testing from this date on

MAJOR_LABELS = {"suspended", "part-suspended", "severe-delays"}
MAJOR_MINUTES = 60
ALERTS_END = "2026-08-12"   # the MTA alert data stops here; later snapshots get "unknown"
USUAL_KEYS = ["PULocationID", "is_weekend", "slot"]

# Alerts and the station list name some lines differently; translate alert names to match
LINE_ALIASES = {"6X": "6", "7X": "7", "FX": "F", "GS": "S", "FS": "S", "H": "S", "SI": "SIR"}


def add_time_features(w):
    """Add hour, minute, day of week and weekend clues from the snapshot's start time."""
    t = w["window_start"]
    return w.assign(
        hour=t.dt.hour,
        minute=t.dt.minute,
        day_of_week=t.dt.day_of_week,              # Monday = 0 ... Sunday = 6
        is_weekend=(t.dt.day_of_week >= 5).astype(int),
    )


def add_weather(w, weather_file=WEATHER_FILE):
    """Attach the weather from the start of each snapshot's hour."""
    weather = pd.read_parquet(weather_file).drop_duplicates("time")
    weather = weather.rename(columns={"time": "weather_hour"})
    w = w.assign(weather_hour=w["window_start"].dt.floor("h"))
    w = w.merge(weather, on="weather_hour", how="left")
    w["is_raining"] = (w["precipitation"] >= 0.01).astype(int)
    return w.drop(columns="weather_hour")


def special_nights():
    """Big party nights that aren't official holidays."""
    days = []
    for y in YEARS:
        days += [f"{y}-03-17", f"{y}-10-31", f"{y}-12-24", f"{y}-12-31"]
    for day, name in US_HOLIDAYS.items():
        if "Thanksgiving" in name:
            days.append(str(day - timedelta(days=1)))   # the night before Thanksgiving
    return pd.to_datetime(days)


def add_holiday_features(w):
    """Mark official holidays and big party nights. Times before 6 a.m. count as the night before."""
    night_of = (w["window_start"] - pd.Timedelta(hours=6)).dt.normalize()
    holiday_dates = pd.to_datetime(list(US_HOLIDAYS.keys()))
    return w.assign(
        is_holiday=night_of.isin(holiday_dates).astype(int),
        is_special_night=night_of.isin(special_nights()).astype(int),
    )


def make_usual_lookup(train):
    """From the given (training) snapshots: the usual price per zone, weekday/weekend and
    15-minute slot, and how much it usually changes over the next 30 and 60 minutes.
    The app loads this same table to fill in these clues live."""
    train = train.assign(slot=train["hour"] * 4 + train["minute"] // 15)
    usual = (train.groupby(USUAL_KEYS)["fare_per_mile"].median()
             .rename("usual_fare_per_mile").reset_index())
    for minutes in (30, 60):
        later = usual[USUAL_KEYS + ["usual_fare_per_mile"]].rename(
            columns={"usual_fare_per_mile": f"usual_fare_{minutes}min_later"})
        later["slot"] = (later["slot"] - minutes // 15) % 96
        usual = usual.merge(later, on=USUAL_KEYS, how="left")
        usual[f"usual_change_{minutes}min"] = (usual[f"usual_fare_{minutes}min_later"]
                                               / usual["usual_fare_per_mile"] - 1).fillna(0)
    return usual[USUAL_KEYS + ["usual_fare_per_mile", "usual_change_30min", "usual_change_60min"]]


def apply_usual_lookup(w, lookup, zone_usual, city_usual):
    """Attach usual-price clues to snapshots; fill gaps with the zone's, then the city's, usual price."""
    w = w.assign(slot=w["hour"] * 4 + w["minute"] // 15).merge(lookup, on=USUAL_KEYS, how="left")
    w[["usual_change_30min", "usual_change_60min"]] = w[["usual_change_30min", "usual_change_60min"]].fillna(0)
    w["usual_fare_per_mile"] = (w["usual_fare_per_mile"]
                                .fillna(w["PULocationID"].map(zone_usual)).fillna(city_usual))
    return w


def add_usual_price(w, split_date=SPLIT_DATE):
    """Add usual-price clues learned from snapshots before `split_date` only (no leakage)."""
    train = w[w["window_start"] < split_date]
    lookup = make_usual_lookup(train)
    zone_usual = train.groupby("PULocationID")["fare_per_mile"].median()
    return apply_usual_lookup(w, lookup, zone_usual, train["fare_per_mile"].median())


def major_incidents(alerts_file=ALERTS_FILE):
    """One row per major subway problem: when it counted as major, and which lines it hit."""
    a = pd.read_parquet(alerts_file)
    a = a[a["agency"] == "NYCT Subway"].copy()
    labels = a["status_label"].fillna("").str.split("|")
    a["is_major_label"] = labels.apply(lambda ls: any(l.strip() in MAJOR_LABELS for l in ls))

    incidents = a.groupby("event_id").agg(start=("date", "min"), end=("date", "max"))
    first_serious = a[a["is_major_label"]].groupby("event_id")["date"].min()
    long_enough = (incidents["end"] - incidents["start"]) >= pd.Timedelta(minutes=MAJOR_MINUTES)
    reached_60 = (incidents["start"] + pd.Timedelta(minutes=MAJOR_MINUTES)).where(long_enough)

    incidents["major_from"] = pd.concat(
        [first_serious.reindex(incidents.index), reached_60], axis=1).min(axis=1)
    incidents = incidents.dropna(subset=["major_from"])

    one_hour_later = incidents["major_from"] + pd.Timedelta(minutes=MAJOR_MINUTES)
    incidents["major_until"] = incidents["end"].where(incidents["end"] > incidents["major_from"],
                                                      one_hour_later)

    lines = (a.groupby("event_id")["affected"]
             .apply(lambda s: sorted({LINE_ALIASES.get(l.strip(), l.strip())
                                      for text in s.dropna() for l in text.split("|") if l.strip()})))
    incidents["lines"] = lines.reindex(incidents.index)
    incidents["slots"] = [pd.date_range(f.ceil("15min"), u.floor("15min"), freq="15min")
                          for f, u in zip(incidents["major_from"], incidents["major_until"])]
    return incidents


def major_subway_counts(alerts_file=ALERTS_FILE):
    """Citywide: for every 15-minute slot, how many major subway problems were active."""
    return major_incidents(alerts_file)["slots"].explode().value_counts()


def add_subway_features(w):
    """Citywide subway clues (tested and dropped from the model in the ablation study; kept for analysis)."""
    counts = major_subway_counts()
    w = w.copy()
    w["subway_known"] = (w["window_start"] < ALERTS_END).astype(int)
    w["major_subway_disruptions"] = w["window_start"].map(counts).fillna(0)
    w.loc[w["subway_known"] == 0, "major_subway_disruptions"] = 0
    return w


def zone_subway_counts(zone_lines_file=ZONE_LINES_FILE):
    """Per zone: for every 15-minute slot, how many major problems hit a line stopping there."""
    inc = major_incidents().reset_index()[["event_id", "slots", "lines"]]
    inc = inc.explode("slots").explode("lines").dropna()
    inc = inc.rename(columns={"slots": "window_start", "lines": "line"})
    inc["window_start"] = pd.to_datetime(inc["window_start"])
    zone_lines = pd.read_parquet(zone_lines_file)
    hits = (inc.merge(zone_lines, on="line")[["LocationID", "window_start", "event_id"]]
            .drop_duplicates())
    return (hits.groupby(["LocationID", "window_start"]).size()
            .rename("zone_major_subway_disruptions").reset_index()
            .rename(columns={"LocationID": "PULocationID"}))


def add_zone_subway_features(w):
    """Per-zone subway clues (tested, not used in the model; used for app rules). Needs `subway_known`."""
    counts = zone_subway_counts()
    w = w.merge(counts, on=["PULocationID", "window_start"], how="left")
    w["zone_major_subway_disruptions"] = w["zone_major_subway_disruptions"].fillna(0)
    w.loc[w["subway_known"] == 0, "zone_major_subway_disruptions"] = 0
    zones_with_subway = pd.read_parquet(ZONE_LINES_FILE)["LocationID"].unique()
    w["zone_has_subway"] = w["PULocationID"].isin(zones_with_subway).astype(int)
    return w