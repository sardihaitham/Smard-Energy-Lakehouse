import numpy as np
import pandas as pd

from smard_lakehouse.forecast import FEATURES, backtest, best_variant, forecast_next_day


def _features(days: int = 150) -> pd.DataFrame:
    """Synthetic feature table where the price is driven by the residual load forecast."""
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="h")
    rng = np.random.default_rng(0)
    resid = 40_000 + 10_000 * np.sin(idx.hour / 24 * 2 * np.pi) + rng.normal(0, 5_000, len(idx))
    price = pd.Series(20 + 0.002 * resid + rng.normal(0, 3, len(idx)), index=idx)
    df = pd.DataFrame({"ts_utc": idx, "ts_berlin": idx, "date_berlin": idx.date, "target_price": price.values})
    for h in (24, 48, 168):
        df[f"price_lag{h}"] = price.shift(h).values
    df["price_mean_1d"] = price.shift(24).rolling(24).mean().values
    df["price_mean_7d"] = price.shift(24).rolling(168).mean().values
    df["price_std_7d"] = price.shift(24).rolling(168).std().values
    df["fc_residual_load_mwh"] = resid
    df["fc_load_mwh"], df["fc_wind_mwh"], df["fc_solar_mwh"] = resid + 10_000, 8_000.0, 2_000.0
    df["fc_renewable_share"] = 10_000 / df["fc_load_mwh"]
    df["residual_load_lag168"] = pd.Series(resid).shift(168).values
    df["hour_berlin"], df["month"] = idx.hour, idx.month
    df["day_of_week"], df["is_weekend"], df["is_holiday"] = 1, 0, 0
    return df


def test_backtest_beats_naive_baselines():
    preds, metrics = backtest(_features(), n_folds=2)
    overall = metrics[metrics["fold"] == "ALL"].set_index("model")
    assert set(overall.index) == {"lgbm", "lgbm_relative", "naive_24h", "naive_1w"}
    assert overall.loc["lgbm", "mae"] < overall.loc["naive_24h", "mae"]
    assert {"pred_lgbm", "pred_lgbm_relative", "actual"} <= set(preds.columns)
    assert best_variant(metrics) in {"lgbm", "lgbm_relative"}


def test_forecast_next_day_only_trains_on_the_past():
    df = _features(60)
    df.loc[df.index[-10:], "target_price"] = np.nan  # newest prices not published yet
    out = forecast_next_day(df, "lgbm")
    assert len(out) == 24
    assert out["ts_utc"].min() == df["ts_utc"].iloc[-24]
    assert out["pred_price"].notna().all()
    assert out["actual"].isna().sum() == 10
    assert set(FEATURES) <= set(df.columns)
