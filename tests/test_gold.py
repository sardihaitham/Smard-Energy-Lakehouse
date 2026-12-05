from datetime import datetime

from smard_lakehouse.bronze import read_landing
from smard_lakehouse.gold import build_daily_market, build_price_features
from smard_lakehouse.silver import build_silver


def test_lag_features_only_use_the_past(spark, landing):
    silver = build_silver(read_landing(spark, str(landing)))
    feats = {r["ts_utc"]: r for r in build_price_features(spark, silver).collect()}
    prices = {r["ts_utc"]: r["price_eur_mwh"] for r in silver.collect()}

    t = datetime(2024, 4, 5, 12)
    row = feats[t]
    assert row["target_price"] == prices[t]
    assert row["price_lag24"] == prices[datetime(2024, 4, 4, 12)]
    assert row["price_lag168"] == prices[datetime(2024, 3, 29, 12)]
    # first hour has no history
    assert feats[datetime(2024, 3, 25, 0)]["price_lag24"] is None
    # same-hour inputs are the TSO forecasts: 61,000 load - 12,000 wind - 4,000 solar
    assert row["fc_residual_load_mwh"] == 45_000.0
    assert abs(row["fc_renewable_share"] - 16_000 / 61_000) < 1e-9


def test_calendar_features(spark, landing):
    silver = build_silver(read_landing(spark, str(landing)))
    feats = {r["ts_utc"]: r for r in build_price_features(spark, silver).collect()}
    good_friday = feats[datetime(2024, 3, 29, 12)]
    assert good_friday["is_holiday"] == 1
    assert good_friday["is_weekend"] == 0
    assert feats[datetime(2024, 3, 30, 12)]["is_weekend"] == 1  # Saturday


def test_daily_market(spark, landing):
    daily = build_daily_market(build_silver(read_landing(spark, str(landing))))
    first = daily.orderBy("date_berlin").first()
    assert first["hours"] == 23  # 2024-03-25 00:00 UTC is already 01:00 in Berlin
    assert daily.where("hours = 24").count() > 15
