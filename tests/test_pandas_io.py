import os
import time
from datetime import datetime

import pandas as pd
import pytest

from smard_lakehouse.pandas_io import to_delta, to_pandas


@pytest.fixture
def berlin_local_time():
    """Pretend this computer runs on Berlin time, like a typical German laptop."""
    old = os.environ.get("TZ")
    os.environ["TZ"] = "Europe/Berlin"
    time.tzset()
    yield
    if old is None:
        del os.environ["TZ"]
    else:
        os.environ["TZ"] = old
    time.tzset()


def test_to_pandas_survives_daylight_saving_fall_back(spark, berlin_local_time):
    # 2024-10-27: clocks go back in Berlin, so 00:00 and 01:00 UTC are both "02:xx" local time
    hours = [datetime(2024, 10, 26, 23), datetime(2024, 10, 27, 0), datetime(2024, 10, 27, 1)]
    df = spark.createDataFrame([(h.isoformat(),) for h in hours], "s string") \
        .selectExpr("to_timestamp(s) AS ts_utc")
    pdf = to_pandas(df)
    assert pdf["ts_utc"].is_unique
    assert list(pdf["ts_utc"]) == [pd.Timestamp(h) for h in hours]


def test_round_trip_through_delta(spark, tmp_path):
    pdf = pd.DataFrame({"ts_utc": pd.date_range("2024-03-31", periods=4, freq="h"), "x": [1.0, 2, 3, 4]})
    to_delta(spark, pdf, str(tmp_path / "t"))
    back = to_pandas(spark.read.format("delta").load(str(tmp_path / "t"))).sort_values("ts_utc")
    assert list(back["ts_utc"]) == list(pdf["ts_utc"])
