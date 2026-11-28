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

# Alerts and the station list name some lines differently; translate alert names to match
LINE_ALIASES = {"6X": "6", "7X": "7", "FX": "F", "GS": "S", "FS": "S", "H": "S", "SI": "SIR"}


def add_time_features(w):
    """Add hour, minute, day of week and weekend clues from the snapshot's start time."""
    t = w["window_start"]
    return w.assign(
        hour=t.dt.hour,
        minute=t.dt.minute,
        day_of_week=t.dt.dayofweek,               # Monday = 0 ... Sunday = 6
        is_weekend=(t.dt.dayofweek >= 5).astype(int),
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


def add_usual_price(w, split_date=SPLIT_DATE):
    """Add the usual price for each zone and time slot, learned from training months only,
    and how much the price usually changes over the next 30 and 60 minutes."""
    w = w.assign(slot=w["hour"] * 4 + w["minute"] // 15)   # 0 to 95: which 15-minute slot of the day
    train = w[w["window_start"] < split_date]
    keys = ["PULocationID", "is_weekend", "slot"]

    usual = (train.groupby(keys)["fare_per_mile"].median()
             .rename("usual_fare_per_mile").reset_index())
    w = w.merge(usual, on=keys, how="left")

    for minutes in (30, 60):
        later = usual.rename(columns={"usual_fare_per_mile": f"usual_fare_{minutes}min_later"})
        later["slot"] = (later["slot"] - minutes // 15) % 96
        w = w.merge(later, on=keys, how="left")
        w[f"usual_change_{minutes}min"] = (w[f"usual_fare_{minutes}min_later"]
                                           / w["usual_fare_per_mile"] - 1).fillna(0)

    zone_usual = train.groupby("PULocationID")["fare_per_mile"].median()
    w["usual_fare_per_mile"] = w["usual_fare_per_mile"].fillna(w["PULocationID"].map(zone_usual))
    w["usual_fare_per_mile"] = w["usual_fare_per_mile"].fillna(train["fare_per_mile"].median())
    return w


def major_incidents(alerts_file=ALERTS_FILE):
    """One row per major subway problem: when it counted as major, and which lines it hit.

    A problem counts as major from its first serious label, or once it has actually
    lasted 60 minutes, so no snapshot uses information from the future.
    """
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

    # Every line mentioned in any alert about this problem, translated to station-list names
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
    """Add how many major subway disruptions are active at each snapshot's start (citywide).

    After the alert data ends, the count is unknown: `subway_known` says whether we have
    data (1) or not (0), and the count is filled with 0.
    """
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
            .drop_duplicates())   # one problem counts once per zone, even if it hits two lines there
    return (hits.groupby(["LocationID", "window_start"]).size()
            .rename("zone_major_subway_disruptions").reset_index()
            .rename(columns={"LocationID": "PULocationID"}))


def add_zone_subway_features(w):
    """Add per-zone subway clues. Needs `subway_known` (run add_subway_features first)."""
    counts = zone_subway_counts()
    w = w.merge(counts, on=["PULocationID", "window_start"], how="left")
    w["zone_major_subway_disruptions"] = w["zone_major_subway_disruptions"].fillna(0)
    w.loc[w["subway_known"] == 0, "zone_major_subway_disruptions"] = 0
    zones_with_subway = pd.read_parquet(ZONE_LINES_FILE)["LocationID"].unique()
    w["zone_has_subway"] = w["PULocationID"].isin(zones_with_subway).astype(int)
    return w