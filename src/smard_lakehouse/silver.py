"""Silver layer: one clean row per hour, all series side by side, with data quality checks."""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from smard_lakehouse.smard_client import SERIES

SERIES_NAMES = list(SERIES)
RENAMES = {"price_day_ahead": "price_eur_mwh", **{n: f"{n}_mwh" for n in SERIES_NAMES if n != "price_day_ahead"}}
VALUE_COLS = list(RENAMES.values())
HOUR_MS = 3_600_000


def off_grid_rows(bronze: DataFrame) -> DataFrame:
    """Bronze rows whose timestamp is not on a full hour."""
    return bronze.where(F.col("ts_ms") % HOUR_MS != 0)


def build_silver(bronze: DataFrame) -> DataFrame:
    bronze = bronze.where(F.col("ts_ms") % HOUR_MS == 0)
    wide = bronze.groupBy("ts_ms").pivot("series_name", SERIES_NAMES).agg(F.first("value"))
    for old, new in RENAMES.items():
        wide = wide.withColumnRenamed(old, new)
    ts_utc = F.timestamp_millis("ts_ms")
    berlin = F.from_utc_timestamp(ts_utc, "Europe/Berlin")
    return (
        wide.select(
            ts_utc.alias("ts_utc"),
            berlin.alias("ts_berlin"),
            F.to_date(berlin).alias("date_berlin"),
            F.hour(berlin).alias("hour_berlin"),
            *VALUE_COLS,
        )
        .withColumn("is_negative_price", F.col("price_eur_mwh") < 0)
        .withColumn("has_missing", F.greatest(*[F.col(c).isNull() for c in VALUE_COLS]))
        .withColumn("year", F.year("ts_utc"))
    )


def quality_report(silver: DataFrame) -> dict:
    """Simple data quality checks. Problems are reported, not silently dropped."""
    stats = silver.agg(
        F.count("*").alias("rows"),
        F.countDistinct("ts_utc").alias("distinct_hours"),
        F.min("ts_utc").alias("first_hour"),
        F.max("ts_utc").alias("last_hour"),
        F.sum(F.col("is_negative_price").cast("int")).alias("negative_price_hours"),
        F.sum(F.col("has_missing").cast("int")).alias("rows_with_missing_values"),
        *[F.sum(F.col(c).isNull().cast("int")).alias(f"nulls_{c}") for c in VALUE_COLS],
    ).first().asDict()
    span_hours = int((stats["last_hour"] - stats["first_hour"]).total_seconds() // 3600) + 1
    stats["missing_hours_in_range"] = span_hours - stats["distinct_hours"]
    stats["duplicate_hours"] = stats["rows"] - stats["distinct_hours"]
    return stats
