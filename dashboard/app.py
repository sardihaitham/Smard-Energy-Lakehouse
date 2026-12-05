"""Streamlit dashboard on the gold Delta tables.

Reads Delta with `deltalake` (delta-rs), so the dashboard does not need to start Spark.
Run: streamlit run dashboard/app.py
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from deltalake import DeltaTable
from deltalake.exceptions import TableNotFoundError

GOLD = Path(__file__).resolve().parents[1] / "data" / "gold"

# Validated colorblind-safe categorical palette, fixed order (one colour per entity)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#9c9c9c"
SOURCES = {  # column -> (label, colour); colour follows the source, never its rank
    "gen_wind_onshore_mwh": ("Wind onshore", COLORS[0]),
    "gen_wind_offshore_mwh": ("Wind offshore", COLORS[6]),
    "gen_solar_mwh": ("Solar", COLORS[3]),
    "gen_biomass_mwh": ("Biomass", COLORS[5]),
    "gen_hydro_mwh": ("Hydro", COLORS[2]),
    "gen_gas_mwh": ("Gas", COLORS[1]),
    "gen_hard_coal_mwh": ("Hard coal", COLORS[7]),
    "gen_lignite_mwh": ("Lignite", COLORS[4]),
}
LAYOUT = {"template": "plotly_white", "hovermode": "x unified", "margin": {"l": 10, "r": 10, "t": 40, "b": 10},
          "legend": {"orientation": "h", "y": -0.15}}

st.set_page_config(page_title="German power market lakehouse", layout="wide")


@st.cache_data(ttl=600)
def load(table: str) -> pd.DataFrame:
    df = DeltaTable(str(GOLD / table)).to_pandas(engine="datafusion")
    for c in df.columns:  # Delta stores UTC; drop the tz label (ts_berlin is already Berlin wall time)
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.tz_localize(None)
    return df


try:
    daily = load("daily_market")
    daily["date_berlin"] = pd.to_datetime(daily["date_berlin"])
    daily = daily.sort_values("date_berlin")
except TableNotFoundError as exc:  # friendly message instead of a stack trace
    st.error(f"Gold tables not found ({exc}). Run the pipeline first: `make pipeline`.")
    st.stop()

st.title("⚡ German power market lakehouse")
st.caption("Day-ahead prices, generation and demand from SMARD (Bundesnetzagentur) · "
           "PySpark + Delta Lake medallion pipeline")

# ---------- filter row ----------
min_d, max_d = daily["date_berlin"].min().date(), daily["date_berlin"].max().date()
default_start = max(min_d, (pd.Timestamp(max_d) - pd.DateOffset(years=1)).date())
start, end = st.slider("Date range", min_value=min_d, max_value=max_d, value=(default_start, max_d))
view = daily[(daily["date_berlin"].dt.date >= start) & (daily["date_berlin"].dt.date <= end)]

# ---------- KPI tiles ----------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Average price", f"{view['price_avg'].mean():.1f} €/MWh")
k2.metric("Negative-price hours", f"{int(view['negative_price_hours'].sum()):,}")
renew, fossil = view["renewable_mwh"].sum(), view["fossil_mwh"].sum()
k3.metric("Renewable share", f"{renew / (renew + fossil):.0%}")
k4.metric("Price range", f"{view['price_min'].min():.0f} to {view['price_max'].max():.0f} €/MWh")

tab_price, tab_mix, tab_renew, tab_fc = st.tabs(["Prices", "Generation mix", "Renewables vs price", "Forecast"])

with tab_price:
    fig = go.Figure([
        go.Scatter(x=view["date_berlin"], y=view["price_max"], line={"width": 0}, showlegend=False,
                   hoverinfo="skip"),
        go.Scatter(x=view["date_berlin"], y=view["price_min"], fill="tonexty", line={"width": 0},
                   fillcolor="rgba(37,125,224,0.15)", name="Daily min–max", hoverinfo="skip"),
        go.Scatter(x=view["date_berlin"], y=view["price_avg"], line={"color": COLORS[0], "width": 2},
                   name="Daily average", hovertemplate="%{y:.1f} €/MWh"),
    ])
    fig.add_hline(y=0, line={"color": GREY, "width": 1})
    fig.update_layout(title="Day-ahead price (€/MWh)", **LAYOUT)
    st.plotly_chart(fig, width="stretch")

with tab_mix:
    monthly = view.set_index("date_berlin")[list(SOURCES)].resample("MS").sum() / 1e6  # TWh
    fig = go.Figure([
        go.Scatter(x=monthly.index, y=monthly[c], name=label, stackgroup="mix",
                   line={"width": 0.5, "color": color}, fillcolor=color, hovertemplate="%{y:.2f} TWh")
        for c, (label, color) in SOURCES.items()
    ])
    fig.update_layout(title="Monthly generation by source (TWh)", **LAYOUT)
    st.plotly_chart(fig, width="stretch")

with tab_renew:
    fig = go.Figure(go.Scatter(
        x=view["renewable_share"] * 100, y=view["price_avg"], mode="markers",
        marker={"size": 8, "color": COLORS[0], "opacity": 0.6, "line": {"width": 1, "color": "white"}},
        customdata=view["date_berlin"].dt.strftime("%Y-%m-%d"),
        hovertemplate="%{customdata}<br>Renewables %{x:.0f}%<br>Price %{y:.1f} €/MWh<extra></extra>",
    ))
    fig.update_layout(title="More renewables, lower prices (one dot per day)",
                      xaxis_title="Renewable share of generation (%)", yaxis_title="Average price (€/MWh)",
                      **{**LAYOUT, "hovermode": "closest"})
    st.plotly_chart(fig, width="stretch")

with tab_fc:
    try:
        nxt, bt, metrics = load("forecast_next_day"), load("forecast_backtest"), load("forecast_metrics")
    except TableNotFoundError:
        st.info("No forecast yet. Run `python scripts/train_forecast.py`.")
        st.stop()

    best = nxt["model"].iloc[0]
    fig = go.Figure([
        go.Scatter(x=nxt["ts_berlin"], y=nxt["pred_price"], name=f"Forecast ({best})",
                   line={"color": COLORS[0], "width": 2}, hovertemplate="%{y:.1f} €/MWh"),
        go.Scatter(x=nxt["ts_berlin"], y=nxt["price_lag24"], name="Same hour, previous day",
                   line={"color": GREY, "width": 2, "dash": "dot"}, hovertemplate="%{y:.1f} €/MWh"),
    ])
    if nxt["actual"].notna().any():  # SMARD already published this day's prices
        fig.add_trace(go.Scatter(x=nxt["ts_berlin"], y=nxt["actual"], name="Actual price",
                                 line={"color": "#191919", "width": 2}, hovertemplate="%{y:.1f} €/MWh"))
    day = nxt["ts_berlin"].dt.date.iloc[0]
    fig.update_layout(title=f"Day-ahead price forecast for {day} (Berlin time, €/MWh)", **LAYOUT)
    st.plotly_chart(fig, width="stretch")

    st.subheader("How good is the model?")
    overall = metrics[metrics["fold"] == "ALL"].set_index("model")
    gain = 1 - overall.loc[best, "mae"] / overall.loc["naive_24h", "mae"]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Model MAE ({best})", f"{overall.loc[best, 'mae']:.1f} €/MWh",
              delta=f"{gain:.0%} better than naive", delta_color="normal" if gain > 0 else "inverse")
    c2.metric("Naive 24h MAE", f"{overall.loc['naive_24h', 'mae']:.1f} €/MWh")
    c3.metric("Naive 1 week MAE", f"{overall.loc['naive_1w', 'mae']:.1f} €/MWh")

    last = bt[bt["ts_utc"] >= bt["ts_utc"].max() - pd.Timedelta(days=14)]
    fig = go.Figure([
        go.Scatter(x=last["ts_utc"], y=last["actual"], name="Actual", line={"color": "#191919", "width": 2}),
        go.Scatter(x=last["ts_utc"], y=last[f"pred_{best}"], name="Model",
                   line={"color": COLORS[0], "width": 2}),
        go.Scatter(x=last["ts_utc"], y=last["pred_naive_24h"], name="Naive 24h",
                   line={"color": COLORS[1], "width": 1.5, "dash": "dot"}),
    ])
    fig.update_layout(title="Backtest: last 14 days (UTC, €/MWh)", **LAYOUT)
    st.plotly_chart(fig, width="stretch")

    with st.expander("Backtest metrics per month"):
        st.dataframe(metrics.pivot(index="fold", columns="model", values="mae").round(2),
                     width="stretch")

with st.expander("Data table (daily)"):
    st.dataframe(view.sort_values("date_berlin", ascending=False), width="stretch")
