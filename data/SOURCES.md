# Data sources

Every dataset used in this project, where it came from, and when it was downloaded.

## NYC TLC trip records

Source page: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
File address pattern: https://d37ci6vzurychx.cloudfront.net/trip-data/{dataset}_tripdata_{YYYY-MM}.parquet

| Dataset | Months | How | Downloaded |
|---|---|---|---|
| High Volume FHV (Uber/Lyft), `fhvhv` | Oct 2025 | Manual | 2026-11-13 |
| Yellow Taxi, `yellow` | Oct 2025 | Manual | 2026-11-13 |
| Green Taxi, `green` | Oct 2025 | Manual | 2026-11-13 |
| High Volume FHV, Yellow, Green | Nov 2025 | Manual | 2026-11-16 |
| High Volume FHV, Yellow, Green | Jan 2025 – Sep 2026 (all other months) | `src/download.py` | 2026-11-21 |

## Lookup tables

| Dataset | How | Downloaded |
|---|---|---|
| TLC Taxi Zone Lookup Table (`taxi_zone_lookup.csv`) | Manual | 2026-11-13 |

## Weather

| Dataset | Months | How | Downloaded |
|---|---|---|---|
| Open-Meteo historical hourly weather (Central Park; temperature, precipitation, rain, snowfall, wind, weather code) | Jan 2025 – Sep 2026 | `src/weather.py` | 2026-11-21 |

Source: https://open-meteo.com/en/docs/historical-weather-api

## How to reproduce

Run `python -m src.download` from the project folder. It downloads every month in the configured range and skips files that already exist.