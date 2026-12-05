from smard_lakehouse.silver import build_silver, quality_report
from smard_lakehouse.spark import get_spark

BRONZE = "data/bronze/smard_timeseries"
SILVER = "data/silver/energy_hourly"

if __name__ == "__main__":
    spark = get_spark("silver")
    spark.sparkContext.setLogLevel("WARN")
    silver = build_silver(spark.read.format("delta").load(BRONZE))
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
