"""Gold layer: business-ready daily stats and a feature table for price forecasting."""
import holidays
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

RENEWABLES = ["gen_solar_mwh", "gen_wind_onshore_mwh", "gen_wind_offshore_mwh",
              "gen_biomass_mwh", "gen_hydro_mwh"]
FOSSIL = ["gen_lignite_mwh", "gen_hard_coal_mwh", "gen_gas_mwh"]
HOUR = 3600  # seconds


def _sum(cols: list[str]):
    return sum(F.coalesce(F.col(c), F.lit(0.0)) for c in cols)


def with_derived(silver: DataFrame) -> DataFrame:
    """Add renewable / fossil totals and residual load (load minus wind and solar)."""
    return (
        silver.withColumn("renewable_mwh", _sum(RENEWABLES))
        .withColumn("fossil_mwh", _sum(FOSSIL))
        .withColumn("residual_load_mwh", F.col("load_total_mwh")
                    - _sum(["gen_solar_mwh", "gen_wind_onshore_mwh", "gen_wind_offshore_mwh"]))
        .withColumn("renewable_share", F.col("renewable_mwh") / (F.col("renewable_mwh") + F.col("fossil_mwh")))
    )


def build_daily_market(silver: DataFrame) -> DataFrame:
    """One row per Berlin calendar day: price stats, volumes and renewable share."""
    s = with_derived(silver).where(F.col("price_eur_mwh").isNotNull())
    return (
        s.groupBy("date_berlin")
        .agg(
            F.avg("price_eur_mwh").alias("price_avg"),
            F.min("price_eur_mwh").alias("price_min"),
            F.max("price_eur_mwh").alias("price_max"),
            F.sum(F.col("is_negative_price").cast("int")).alias("negative_price_hours"),
            F.sum("load_total_mwh").alias("load_mwh"),
            F.sum("renewable_mwh").alias("renewable_mwh"),
            F.sum("fossil_mwh").alias("fossil_mwh"),
            *[F.sum(c).alias(c) for c in RENEWABLES + FOSSIL],
            F.count("*").alias("hours"),
        )
        .withColumn("renewable_share", F.col("renewable_mwh") / (F.col("renewable_mwh") + F.col("fossil_mwh")))
        .orderBy("date_berlin")
    )


def _lagged(df: DataFrame, col: str, hours: int) -> DataFrame:
    """Value of `col` exactly `hours` earlier. A join on time is robust to gaps, unlike lag()."""
    return df.select(
        (F.col("ts_s") + hours * HOUR).alias("ts_s"),
        F.col(col).alias(f"{col.replace('_mwh', '').replace('_eur', '')}_lag{hours}"),
    )


def _fc(col: str):
    return F.col(f"fc_{col}_mwh")


def build_price_features(spark: SparkSession, silver: DataFrame) -> DataFrame:
    """Hourly features for a day-ahead forecast. No leakage: measured values are only used if
    they are at least 24h old, and same-hour inputs are the TSOs' day-ahead *forecasts* of load,
    wind and solar, which are published before the auction."""
    s = with_derived(silver).withColumn("ts_s", F.col("ts_utc").cast("long"))
    fc_wind = _fc("wind_onshore") + _fc("wind_offshore")
    feats = s.select(
        "ts_s", "ts_utc", "ts_berlin", "date_berlin", "hour_berlin",
        F.col("price_eur_mwh").alias("target_price"),
        _fc("load").alias("fc_load_mwh"),
        fc_wind.alias("fc_wind_mwh"),
        _fc("solar").alias("fc_solar_mwh"),
        (_fc("load") - fc_wind - _fc("solar")).alias("fc_residual_load_mwh"),
        ((fc_wind + _fc("solar")) / _fc("load")).alias("fc_renewable_share"),
    )
    for col, lags in [("price_eur_mwh", [24, 48, 168]),
                      ("residual_load_mwh", [24, 168]),
                      ("renewable_share", [24])]:
        for h in lags:
            feats = feats.join(_lagged(s, col, h), "ts_s", "left")

    w7 = Window.orderBy("ts_s").rangeBetween(-192 * HOUR, -24 * HOUR)
    w1 = Window.orderBy("ts_s").rangeBetween(-47 * HOUR, -24 * HOUR)
    feats = feats.join(
        s.select("ts_s",
                 F.avg("price_eur_mwh").over(w7).alias("price_mean_7d"),
                 F.stddev("price_eur_mwh").over(w7).alias("price_std_7d"),
                 F.avg("price_eur_mwh").over(w1).alias("price_mean_1d")),
        "ts_s", "left",
    )

    years = range(2015, 2031)
    hol = spark.createDataFrame([(d,) for d in holidays.Germany(years=years)], "date_berlin date") \
        .withColumn("is_holiday", F.lit(1))
    return (
        feats.join(hol, "date_berlin", "left")
        .withColumn("is_holiday", F.coalesce("is_holiday", F.lit(0)))
        .withColumn("day_of_week", F.dayofweek("ts_berlin"))  # 1 = Sunday
        .withColumn("is_weekend", F.col("day_of_week").isin(1, 7).cast("int"))
        .withColumn("month", F.month("ts_berlin"))
        .withColumn("year", F.year("ts_utc"))
        .drop("ts_s")
        .orderBy("ts_utc")
    )
