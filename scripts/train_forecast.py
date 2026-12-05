import pandas as pd
from pyspark.sql import functions as F

from smard_lakehouse.forecast import backtest, forecast_next_day
from smard_lakehouse.gold import with_derived
from smard_lakehouse.spark import get_spark

SILVER = "data/silver/energy_hourly"
FEATURES = "data/gold/price_features"
OUT = "data/gold"


def to_delta(spark, pdf: pd.DataFrame, path: str) -> None:
    pdf = pdf.copy()
    ts_cols = [c for c in pdf.columns if pd.api.types.is_datetime64_any_dtype(pdf[c])]
    for c in ts_cols:
        pdf[c] = (pdf[c] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    sdf = spark.createDataFrame(pdf)
    for c in ts_cols:
        sdf = sdf.withColumn(c, F.timestamp_seconds(c))
    sdf.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(path)


if __name__ == "__main__":
    spark = get_spark("forecast")
    spark.sparkContext.setLogLevel("ERROR")

    history = spark.read.format("delta").load(FEATURES).toPandas()
    silver = with_derived(spark.read.format("delta").load(SILVER)) \
        .select("ts_utc", "price_eur_mwh", "residual_load_mwh").toPandas().set_index("ts_utc")

    preds, metrics = backtest(history)
    to_delta(spark, preds, f"{OUT}/forecast_backtest")
    to_delta(spark, metrics, f"{OUT}/forecast_metrics")
    print("\n=== Backtest, all folds (EUR/MWh, lower is better) ===")
    print(metrics[metrics["fold"] == "ALL"].to_string(index=False))

    nxt = forecast_next_day(history, silver["price_eur_mwh"], silver["residual_load_mwh"])
    to_delta(spark, nxt, f"{OUT}/forecast_next_day")
    print("\n=== Next-day forecast (Berlin time) ===")
    print(nxt[["ts_berlin", "pred_price"]].round({"pred_price": 2}).to_string(index=False))
