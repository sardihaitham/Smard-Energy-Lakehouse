"""Gold layer: business-ready daily stats and a feature table for price forecasting."""
import holidays
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

RENEWABLES = ["gen_solar_mwh", "gen_wind_onshore_mwh", "gen_wind_offshore_mwh",
              "gen_biomass_mwh", "gen_hydro_mwh"]
FOSSIL = ["gen_lignite_mwh", "gen_hard_coal_mwh", "gen_gas_mwh"]
HOUR = 3600


def _sum(cols: list[str]):
    return sum(F.coalesce(F.col(c), F.lit(0.0)) for c in cols)


def with_derived(silver: DataFrame) -> DataFrame:
    return (
        silver.withColumn("renewable_mwh", _sum(RENEWABLES))
        .withColumn("fossil_mwh", _sum(FOSSIL))
        .withColumn("residual_load_mwh", F.col("load_total_mwh")
                    - _sum(["gen_solar_mwh", "gen_wind_onshore_mwh", "gen_wind_offshore_mwh"]))
        .withColumn("renewable_share", F.col("renewable_mwh") / (F.col("renewable_mwh") + F.col("fossil_mwh")))
    )


def build_daily_market(silver: DataFrame) -> DataFrame:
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
    return df.select(
        (F.col("ts_s") + hours * HOUR).alias("ts_s"),
        F.col(col).alias(f"{col.replace('_mwh', '').replace('_eur', '')}_lag{hours}"),
    )


def build_price_features(spark: SparkSession, silver: DataFrame) -> DataFrame:
    """Hourly features using only data older than 24h (no leakage)."""
    s = with_derived(silver).withColumn("ts_s", F.col("ts_utc").cast("long"))
    feats = s.select("ts_s", "ts_utc", "ts_berlin", "date_berlin", "hour_berlin",
                     F.col("price_eur_mwh").alias("target_price"))
    for col, lags in [("price_eur_mwh", [24, 48, 168]),
                      ("residual_load_mwh", [24, 168]),
                      ("renewable_share", [24])]:
        for h in lags:
            feats = feats.join(_lagged(s, col, h), "ts_s", "left")

    w = Window.orderBy("ts_s").rangeBetween(-192 * HOUR, -24 * HOUR)
    feats = feats.join(
        s.select("ts_s",
                 F.avg("price_eur_mwh").over(w).alias("price_mean_7d"),
                 F.stddev("price_eur_mwh").over(w).alias("price_std_7d")),
        "ts_s", "left",
    )

    hol = spark.createDataFrame([(d,) for d in holidays.Germany(years=range(2015, 2031))], "date_berlin date") \
        .withColumn("is_holiday", F.lit(1))
    return (
        feats.join(hol, "date_berlin", "left")
        .withColumn("is_holiday", F.coalesce("is_holiday", F.lit(0)))
        .withColumn("day_of_week", F.dayofweek("ts_berlin"))
        .withColumn("is_weekend", F.col("day_of_week").isin(1, 7).cast("int"))
        .withColumn("month", F.month("ts_berlin"))
        .withColumn("year", F.year("ts_utc"))
        .drop("ts_s")
        .orderBy("ts_utc")
    )
