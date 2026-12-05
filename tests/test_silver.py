from datetime import datetime

from smard_lakehouse.bronze import read_landing
from smard_lakehouse.silver import build_silver, off_grid_rows, quality_report
from tests.conftest import HOUR_MS, START_MS, write_chunk


def test_silver_is_wide_hourly_and_dst_aware(spark, landing):
    silver = build_silver(read_landing(spark, str(landing)))
    assert silver.count() == 21 * 24
    assert {"price_eur_mwh", "load_total_mwh", "is_negative_price", "has_missing"} <= set(silver.columns)

    # Germany switches to summer time on 2024-03-31: Berlin is UTC+1 before, UTC+2 after
    rows = {r["ts_utc"]: r["ts_berlin"] for r in silver.select("ts_utc", "ts_berlin").collect()}
    assert rows[datetime(2024, 3, 25, 12)] == datetime(2024, 3, 25, 13)
    assert rows[datetime(2024, 4, 2, 12)] == datetime(2024, 4, 2, 14)


def test_off_grid_timestamps_are_dropped_and_reported(spark, landing):
    write_chunk(landing, "gen_solar", [[START_MS + 15 * 60 * 1000, 1.0], [START_MS + HOUR_MS, 2.0]])
    bronze = read_landing(spark, str(landing))
    assert off_grid_rows(bronze).count() == 1
    silver = build_silver(bronze)
    report = quality_report(silver)
    assert report["duplicate_hours"] == 0
    assert report["missing_hours_in_range"] == 0
    assert report["nulls_price_eur_mwh"] == 2
