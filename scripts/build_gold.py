from smard_lakehouse.gold import build_daily_market, build_price_features
from smard_lakehouse.spark import get_spark

SILVER = "data/silver/energy_hourly"
GOLD_DAILY = "data/gold/daily_market"
GOLD_FEATURES = "data/gold/price_features"

if __name__ == "__main__":
    spark = get_spark("gold")
    spark.sparkContext.setLogLevel("ERROR")
    silver = spark.read.format("delta").load(SILVER)

    build_daily_market(silver).write.format("delta").mode("overwrite") \
        .option("overwriteSchema", "true").save(GOLD_DAILY)
    build_price_features(spark, silver).write.format("delta").mode("overwrite") \
        .option("overwriteSchema", "true").partitionBy("year").save(GOLD_FEATURES)

    print("\n=== gold.daily_market (last 5 days) ===")
    spark.read.format("delta").load(GOLD_DAILY).orderBy("date_berlin", ascending=False) \
        .select("date_berlin", "price_avg", "price_min", "price_max",
                "negative_price_hours", "renewable_share", "hours").show(5)
    print("=== gold.price_features (last 3 hours) ===")
    spark.read.format("delta").load(GOLD_FEATURES).orderBy("ts_utc", ascending=False) \
        .select("ts_berlin", "target_price", "price_lag24", "price_lag168",
                "price_mean_7d", "is_holiday", "is_weekend").show(3, truncate=False)
