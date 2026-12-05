"""Move data between Spark and pandas without time zone surprises.

Spark's toPandas() converts timestamps to the computer's *local* time zone. Around a daylight
saving change that repeats or skips an hour. So timestamps travel as epoch seconds instead and
come back as naive UTC (or naive Berlin wall-clock time for ts_berlin) values.
"""
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T


def to_pandas(df: DataFrame) -> pd.DataFrame:
    ts_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, T.TimestampType)]
    pdf = df.select(*[F.col(c).cast("long").alias(c) if c in ts_cols else F.col(c) for c in df.columns]) \
        .toPandas()
    for c in ts_cols:
        pdf[c] = pd.to_datetime(pdf[c], unit="s")
    return pdf


def to_delta(spark: SparkSession, pdf: pd.DataFrame, path: str) -> None:
    """pandas -> Delta (overwrite). Naive timestamps are treated as UTC."""
    pdf = pdf.copy()
    ts_cols = [c for c in pdf.columns if pd.api.types.is_datetime64_any_dtype(pdf[c])]
    for c in ts_cols:
        pdf[c] = (pdf[c] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    sdf = spark.createDataFrame(pdf)
    for c in ts_cols:
        sdf = sdf.withColumn(c, F.timestamp_seconds(c))
    sdf.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(path)
