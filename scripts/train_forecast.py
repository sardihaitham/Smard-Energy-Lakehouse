from smard_lakehouse.forecast import backtest, best_variant, forecast_next_day
from smard_lakehouse.pandas_io import to_delta, to_pandas
from smard_lakehouse.spark import get_spark

FEATURES = "data/gold/price_features"
OUT = "data/gold"

if __name__ == "__main__":
    spark = get_spark("forecast")
    spark.sparkContext.setLogLevel("ERROR")
    history = to_pandas(spark.read.format("delta").load(FEATURES))

    preds, metrics = backtest(history)
    to_delta(spark, preds, f"{OUT}/forecast_backtest")
    to_delta(spark, metrics, f"{OUT}/forecast_metrics")
    print("\n=== Backtest, last 6 months (EUR/MWh, lower is better) ===")
    print(metrics[metrics["fold"] == "ALL"].round(2).to_string(index=False))

    variant = best_variant(metrics)
    nxt = forecast_next_day(history, variant)
    to_delta(spark, nxt, f"{OUT}/forecast_next_day")
    print(f"\n=== Forecast for {nxt['ts_berlin'].dt.date.iloc[0]} (Berlin time, model: {variant}) ===")
    print(nxt[["ts_berlin", "pred_price", "actual"]].round({"pred_price": 2, "actual": 2}).to_string(index=False))
