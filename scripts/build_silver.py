from smard_lakehouse.silver import build_silver, off_grid_rows, quality_report
from smard_lakehouse.spark import get_spark

BRONZE = "data/bronze/smard_timeseries"
SILVER = "data/silver/energy_hourly"

if __name__ == "__main__":
    spark = get_spark("silver")
    spark.sparkContext.setLogLevel("WARN")
    bronze = spark.read.format("delta").load(BRONZE)
    off_grid = off_grid_rows(bronze)
    print(f"\nIgnored {off_grid.count()} bronze rows that are not on a full hour:")
    off_grid.select("series_name", "ts_ms", "value").show(5)

    silver = build_silver(bronze)
    (silver.write.format("delta").mode("overwrite")
        .option("overwriteSchema", "true").partitionBy("year").save(SILVER))

    silver = spark.read.format("delta").load(SILVER)
    report = quality_report(silver)
    print("\n=== Data quality report ===")
    for key, value in report.items():
        print(f"{key:32} {value}")
    assert report["duplicate_hours"] == 0, "duplicate hours in silver!"

    silver.select("ts_utc", "ts_berlin", "price_eur_mwh", "load_total_mwh", "gen_solar_mwh") \
        .orderBy("ts_utc", ascending=False).show(5, truncate=False)
