# ⚡ German Power Market Lakehouse

[![CI](https://github.com/sardihaitham/Smard-Energy-Lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/sardihaitham/Smard-Energy-Lakehouse/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PySpark](https://img.shields.io/badge/PySpark-3.5-E25A1C)
![Delta Lake](https://img.shields.io/badge/Delta%20Lake-3.3-00ADD4)

An end-to-end **data lakehouse** on German electricity market data from
[SMARD](https://www.smard.de) (Bundesnetzagentur): hourly day-ahead prices, demand and
generation by source since 2021, plus the grid operators' day-ahead forecasts of load, wind and solar. It is built with **PySpark + Delta Lake** in a
medallion architecture, adds a **day-ahead price forecast** that beats naive baselines, and
ships a **Streamlit dashboard**. Everything runs locally for free.

![Dashboard](docs/img/dashboard_prices.png)

## Architecture

```mermaid
flowchart LR
    API["SMARD API<br/>(JSON, weekly chunks)"] -->|download.py<br/>incremental| L["Landing<br/>raw JSON files"]
    L -->|Spark| B["🥉 Bronze<br/>smard_timeseries<br/>1 row / series / hour<br/>Delta MERGE (idempotent)"]
    B -->|Spark| S["🥈 Silver<br/>energy_hourly<br/>wide, typed, DST-aware<br/>+ data quality report"]
    S -->|Spark| G1["🥇 Gold<br/>daily_market"]
    S -->|Spark| G2["🥇 Gold<br/>price_features"]
    G2 -->|LightGBM| G3["🥇 Gold<br/>forecast_backtest<br/>forecast_metrics<br/>forecast_next_day"]
    G1 --> D["📊 Streamlit dashboard<br/>(reads Delta via delta-rs)"]
    G3 --> D
```

| Layer | Table | What it holds |
|---|---|---|
| Bronze | `smard_timeseries` | Every SMARD value as it arrived, one row per series and hour, with source file and ingestion time. Loaded with a Delta `MERGE`, so reruns never duplicate and corrected values are updated. |
| Silver | `energy_hourly` | One row per hour with price, load and 8 generation sources as columns. UTC and Berlin time (DST handled), flags for negative prices and missing values, plus a data quality report. |
| Gold | `daily_market` | Daily average/min/max price, negative-price hours, generation by source, renewable share. |
| Gold | `price_features` | Leakage-free hourly features: TSO day-ahead forecasts of load, wind and solar (and the forecast residual load), price lags (24h, 48h, 1 week), 1-day and 7-day mean and volatility, calendar and German public holidays. |
| Gold | `forecast_*` | Rolling backtest predictions, error metrics, and the next-day forecast. |

## Results

Rolling-origin backtest over the 6 months up to December 2026 (train on everything before
each month, predict the month; about 3,800 hours):

| Model | MAE (€/MWh) | RMSE (€/MWh) |
|---|---|---|
| **LightGBM** | **37.65** | **52.48** |
| LightGBM, relative to 7-day mean | 38.21 | 52.52 |
| Naive: same hour yesterday | 41.28 | 68.02 |
| Naive: same hour last week | 58.74 | 85.84 |

The model cuts the MAE by **9%** and the RMSE by **23%** against the best naive rule: it
mostly avoids the large misses. Honest caveat: late 2026 was extremely volatile (daily
averages above 500 €/MWh in early December), and the model has no fuel or CO₂ prices, which
drive the overall price level. Adding those is the obvious next step.

## Quickstart

Requirements: Python 3.10+ and Java 17 (on Windows, use WSL2).

```bash
git clone https://github.com/sardihaitham/Smard-Energy-Lakehouse.git
cd Smard-Energy-Lakehouse
python3 -m venv .venv && source .venv/bin/activate
make install
make pipeline     # download -> bronze -> silver -> gold -> forecast (first run ~10 min)
make dashboard    # http://localhost:8501
```

Or with Docker:

```bash
docker compose run --rm pipeline
docker compose up dashboard      # http://localhost:8501
```

Run `make pipeline` again any time: the download is incremental and every layer is idempotent.

## Project structure

```
├── src/smard_lakehouse/
│   ├── smard_client.py   # SMARD API client + incremental raw download
│   ├── spark.py          # local SparkSession with Delta Lake
│   ├── bronze.py         # landing JSON -> Delta (MERGE)
│   ├── silver.py         # wide hourly table + data quality checks
│   ├── gold.py           # daily market stats + forecast features
│   └── forecast.py       # LightGBM, baselines, rolling backtest, next-day forecast
├── scripts/              # one entry point per pipeline stage
├── dashboard/app.py      # Streamlit dashboard
├── tests/                # pytest: unit + Spark tests on synthetic SMARD data
├── Dockerfile, docker-compose.yml, Makefile
└── .github/workflows/ci.yml
```

## Design decisions

- **Delta Lake MERGE in bronze.** SMARD republishes the newest week while it fills up and
  sometimes corrects values. An upsert keyed on (series, hour) makes every run idempotent.
- **Flag, don't drop.** Silver keeps hours with missing values and reports them; stray
  timestamps that are not on a full hour are excluded and listed.
- **No leakage.** Measured values are only used if they are at least 24h old. For the target
  hour the model uses the TSOs' day-ahead *forecasts* of load, wind and solar, which are
  published before the auction, exactly like a real trading desk would.
- **Two model variants, chosen by backtest.** One predicts the price, the other predicts the
  gap to last week's average price (more robust when the whole price level shifts). Recent
  data is weighted more (1-year half-life). The variant with the lower backtest MAE is used.
- **Time zones are explicit.** Spark runs in UTC, and data moves between Spark and pandas as
  epoch seconds, so a laptop's local time zone and DST changes can't duplicate an hour.
- **Honest evaluation.** A rolling monthly backtest, always compared with naive baselines.
- **Right tool per job.** Spark for the data engineering, LightGBM on the ~50k-row gold
  table for modelling, and delta-rs for a dashboard that starts without a JVM.

## Screenshots

| Generation mix | Forecast |
|---|---|
| ![Mix](docs/img/dashboard_mix.png) | ![Forecast](docs/img/dashboard_forecast.png) |

## Data source & licence

Data: Bundesnetzagentur | [SMARD.de](https://www.smard.de), see their
[terms of use](https://www.smard.de/en/datennutzung). Code: MIT.

