"""Day-ahead price forecast: LightGBM vs. naive baselines, with a rolling monthly backtest.

Spark does the heavy data engineering; the model works on the gold feature table in pandas
(about 50k rows), which is how many real teams split it.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

# Only inputs that are known before the day-ahead auction (see gold.build_price_features).
FEATURES = [
    "hour_berlin", "day_of_week", "is_weekend", "is_holiday", "month",
    "price_lag24", "price_lag48", "price_lag168", "price_mean_1d", "price_mean_7d", "price_std_7d",
    "residual_load_lag168",
    "fc_load_mwh", "fc_wind_mwh", "fc_solar_mwh", "fc_residual_load_mwh", "fc_renewable_share",
]
TARGET = "target_price"
MODEL_PARAMS = {
    "n_estimators": 800, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 30,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "verbose": -1,
}
HALF_LIFE_DAYS = 365  # recent data counts more: the market changes (gas prices, more solar, ...)
# "lgbm" predicts the price itself. "lgbm_relative" predicts the gap to last week's mean price,
# which copes better when the whole price level shifts.
VARIANTS = {"lgbm": False, "lgbm_relative": True}


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, relative: bool) -> np.ndarray:
    train = train.dropna(subset=[TARGET, "price_mean_7d"])
    age_days = (train["ts_utc"].max() - train["ts_utc"]).dt.total_seconds() / 86400
    weights = 0.5 ** (age_days / HALF_LIFE_DAYS)
    base_train = train["price_mean_7d"] if relative else 0.0
    base_test = test["price_mean_7d"].to_numpy() if relative else 0.0
    model = lgb.LGBMRegressor(**MODEL_PARAMS)
    model.fit(train[FEATURES], train[TARGET] - base_train, sample_weight=weights)
    return model.predict(test[FEATURES]) + base_test


def _metrics(actual: pd.Series, pred: pd.Series) -> dict:
    err = pred - actual
    return {"mae": float(err.abs().mean()), "rmse": float(np.sqrt((err ** 2).mean()))}


def backtest(df: pd.DataFrame, n_folds: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling-origin backtest: for each of the last `n_folds` months, train on everything
    before that month and predict the month. Returns (predictions, metrics)."""
    df = df.dropna(subset=[TARGET]).sort_values("ts_utc").copy()
    df["fold"] = df["ts_berlin"].dt.to_period("M").astype(str)
    preds = []
    for fold in sorted(df["fold"].unique())[-n_folds:]:
        train, test = df[df["fold"] < fold], df[df["fold"] == fold]
        if len(train) < 24 * 60:  # need at least ~2 months of history to train
            continue
        out = test[["ts_utc", "fold", TARGET, "price_lag24", "price_lag168"]].copy()
        for name, relative in VARIANTS.items():
            out[f"pred_{name}"] = fit_predict(train, test, relative)
        preds.append(out)
    preds = pd.concat(preds).rename(columns={
        TARGET: "actual", "price_lag24": "pred_naive_24h", "price_lag168": "pred_naive_1w"})

    models = [*VARIANTS, "naive_24h", "naive_1w"]
    rows = []
    for fold, g in list(preds.groupby("fold")) + [("ALL", preds)]:
        for name in models:
            ok = g.dropna(subset=[f"pred_{name}"])
            rows.append({"fold": fold, "model": name, "hours": len(ok),
                         **_metrics(ok["actual"], ok[f"pred_{name}"])})
    return preds, pd.DataFrame(rows)


def best_variant(metrics: pd.DataFrame) -> str:
    """The LightGBM variant with the lowest overall backtest MAE."""
    overall = metrics[(metrics["fold"] == "ALL") & metrics["model"].isin(list(VARIANTS))]
    return overall.sort_values("mae")["model"].iloc[0]


def forecast_next_day(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Forecast the newest day that has TSO forecasts, training only on the hours before it.
    If SMARD already published that day's prices, `actual` shows them for comparison."""
    ready = df.dropna(subset=["fc_load_mwh", "price_lag24"])
    day = ready["date_berlin"].max()
    test = ready[ready["date_berlin"] == day].sort_values("ts_utc")
    train = df[df["ts_utc"] < test["ts_utc"].min()]
    out = test[["ts_utc", "ts_berlin", "price_lag24", TARGET]].rename(columns={TARGET: "actual"})
    out["pred_price"] = fit_predict(train, test, VARIANTS[variant])
    out["model"] = variant
    return out

