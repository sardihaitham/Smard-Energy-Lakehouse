"""Bronze layer: raw SMARD chunks -> one Delta row per (series, timestamp)."""
from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from smard_lakehouse.smard_client import SERIES

RAW_SCHEMA = T.StructType([
    T.StructField("meta_data", T.StructType([
        T.StructField("version", T.LongType()),
        T.StructField("created", T.LongType()),
    ])),
    T.StructField("series", T.ArrayType(T.ArrayType(T.DoubleType()))),
])


def read_landing(spark: SparkSession, landing_dir: str) -> DataFrame:
    """Read every landing JSON file and explode it into rows."""
    raw = (
        spark.read.schema(RAW_SCHEMA)
        .option("multiLine", True)
        .json(f"{landing_dir}/*/*.json")
        .select("series", F.col("_metadata.file_path").alias("source_file"))
    )
    series_meta = spark.createDataFrame(
        [(name, fid, region) for name, (fid, region) in SERIES.items()],
        "series_name string, filter_id int, region string",
    )
    return (
        raw.withColumn("series_name", F.regexp_extract("source_file", r"/([^/]+)/\d+\.json$", 1))
        .select("series_name", "source_file", F.explode("series").alias("point"))
        .select(
            "series_name",
            F.col("point")[0].cast("long").alias("ts_ms"),
            F.col("point")[1].alias("value"),
            "source_file",
        )
        .where(F.col("value").isNotNull())
        .dropDuplicates(["series_name", "ts_ms"])
        .join(series_meta, "series_name", "left")
        .withColumn("ingested_at", F.current_timestamp())
    )


def upsert_bronze(spark: SparkSession, df: DataFrame, path: str) -> None:
    """Idempotent load: insert new hours, update hours whose value changed."""
    if not DeltaTable.isDeltaTable(spark, path):
        df.write.format("delta").partitionBy("series_name").save(path)
        return
    (
        DeltaTable.forPath(spark, path).alias("t")
        .merge(df.alias("s"), "t.series_name = s.series_name AND t.ts_ms = s.ts_ms")
        .whenMatchedUpdateAll(condition="t.value <> s.value")
        .whenNotMatchedInsertAll()
        .execute()
    )
