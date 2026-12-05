from delta.tables import DeltaTable

from smard_lakehouse.bronze import read_landing, upsert_bronze
from smard_lakehouse.spark import get_spark

LANDING = "data/landing"
BRONZE = "data/bronze/smard_timeseries"

if __name__ == "__main__":
    spark = get_spark("bronze")
    spark.sparkContext.setLogLevel("WARN")
    upsert_bronze(spark, read_landing(spark, LANDING), BRONZE)
    bronze = spark.read.format("delta").load(BRONZE)
    bronze.groupBy("series_name").agg(
        {"ts_ms": "count", "value": "avg"}
    ).orderBy("series_name").show(truncate=False)
    DeltaTable.forPath(spark, BRONZE).history().select("version", "timestamp", "operation").show(truncate=False)
