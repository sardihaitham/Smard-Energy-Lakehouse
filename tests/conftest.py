import json
from pathlib import Path

import pytest

from smard_lakehouse.spark import get_spark

HOUR_MS = 3_600_000
# 2024-03-25 00:00 UTC, a Monday, the week before the switch to summer time
START_MS = 1_711_324_800_000


@pytest.fixture(scope="session")
def spark():
    session = get_spark("tests")
    session.sparkContext.setLogLevel("ERROR")
    session.conf.set("spark.sql.shuffle.partitions", "2")  # tiny data, keep tests fast
    yield session
    session.stop()


def write_chunk(landing: Path, series: str, points: list[list]) -> None:
    """Write one SMARD-shaped JSON chunk, named after its first timestamp like the real API."""
    folder = landing / series
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{points[0][0]}.json").write_text(
        json.dumps({"meta_data": {"version": 1, "created": points[0][0]}, "series": points}))


@pytest.fixture
def landing(tmp_path: Path) -> Path:
    """Three weeks of hourly price, load and TSO forecasts; the last 2 price hours are not published yet."""
    hours = 21 * 24
    price = [[START_MS + h * HOUR_MS, float(50 + h % 24)] for h in range(hours)]
    price[-1][1] = price[-2][1] = None
    load = [[START_MS + h * HOUR_MS, 60_000.0] for h in range(hours)]
    write_chunk(tmp_path, "price_day_ahead", price)
    write_chunk(tmp_path, "load_total", load)
    # TSO forecasts: published for the same hours as the prices (and slightly beyond)
    write_chunk(tmp_path, "fc_load", [[t, 61_000.0] for t, _ in load])
    write_chunk(tmp_path, "fc_wind_onshore", [[t, 10_000.0] for t, _ in load])
    write_chunk(tmp_path, "fc_wind_offshore", [[t, 2_000.0] for t, _ in load])
    write_chunk(tmp_path, "fc_solar", [[t, 4_000.0] for t, _ in load])
    return tmp_path
