"""Day-ahead price forecast: LightGBM vs. naive baselines, with a rolling monthly backtest."""
from __future__ import annotations

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

FEATURES = [
    "hour_berlin", "day_of_week", "is_weekend", "is_holiday", "month",
    "price_lag24", "price_lag48", "price_lag168", "price_mean_7d", "price_std_7d",
    "residual_load_lag168",
]
TARGET = "target_price"
MODEL_PARAMS = {
    "n_estimators": 600, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 30,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "verbose": -1,
}


def new_model() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**MODEL_PARAMS)


def _metrics(actual: pd.Series, pred: pd.Series) -> dict:
    err = pred - actual
    return {"mae": float(err.abs().mean()), "rmse": float(np.sqrt((err ** 2).mean()))}


def backtest(df: pd.DataFrame, n_folds: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.dropna(subset=[TARGET]).sort_values("ts_utc").copy()
    df["fold"] = df["ts_berlin"].dt.to_period("M").astype(str)
    preds = []
    for fold in sorted(df["fold"].unique())[-n_folds:]:
        train, test = df[df["fold"] < fold], df[df["fold"] == fold]
        if len(train) < 24 * 60:
            continue
        model = new_model().fit(train[FEATURES], train[TARGET])
        preds.append(test[["ts_utc", "fold", TARGET, "price_lag24", "price_lag168"]].assign(
            pred_model=model.predict(test[FEATURES])))
    preds = pd.concat(preds).rename(columns={
        TARGET: "actual", "price_lag24": "pred_naive_24h", "price_lag168": "pred_naive_1w"})

    rows = []
    for fold, g in list(preds.groupby("fold")) + [("ALL", preds)]:
        for name in ["pred_model", "pred_naive_24h", "pred_naive_1w"]:
            ok = g.dropna(subset=[name])
            rows.append({"fold": fold, "model": name.removeprefix("pred_"), "hours": len(ok),
                         **_metrics(ok["actual"], ok[name])})
    return preds, pd.DataFrame(rows)


def future_features(prices: pd.Series, residual_load: pd.Series, hours: int = 24) -> pd.DataFrame:
    prices = prices.dropna().sort_index()
    ts = pd.date_range(prices.index.max() + pd.Timedelta(hours=1), periods=hours, freq="h")
    hour = pd.Timedelta(hours=1)
    df = pd.DataFrame({"ts_utc": ts})
    for h in (24, 48, 168):
        df[f"price_lag{h}"] = prices.reindex(ts - h * hour).to_numpy()
    df["residual_load_lag168"] = residual_load.reindex(ts - 168 * hour).to_numpy()
    windows = [prices[(prices.index >= t - 192 * hour) & (prices.index <= t - 24 * hour)] for t in ts]
    df["price_mean_7d"] = [w.mean() for w in windows]
    df["price_std_7d"] = [w.std() for w in windows]

    berlin = ts.tz_localize("UTC").tz_convert("Europe/Berlin")
    german_holidays = holidays.Germany(years=sorted(set(berlin.year)))
    df["ts_berlin"] = berlin.tz_localize(None)
    df["hour_berlin"] = berlin.hour
    df["day_of_week"] = (berlin.day_of_week + 1) % 7 + 1
    df["is_weekend"] = df["day_of_week"].isin([1, 7]).astype(int)
    df["is_holiday"] = [int(d in german_holidays) for d in berlin.date]
    df["month"] = berlin.month
    return df


def forecast_next_day(history: pd.DataFrame, prices: pd.Series, residual_load: pd.Series) -> pd.DataFrame:
    train = history.dropna(subset=[TARGET])
    model = new_model().fit(train[FEATURES], train[TARGET])
    future = future_features(prices, residual_load)
    future["pred_price"] = model.predict(future[FEATURES])
    return future[["ts_utc", "ts_berlin", "pred_price", "price_lag24", "price_lag168"]]
