import json

from delta.tables import DeltaTable

from smard_lakehouse.bronze import read_landing, upsert_bronze
from tests.conftest import START_MS


def test_read_landing_explodes_and_drops_unpublished_hours(spark, landing):
    df = read_landing(spark, str(landing))
    counts = {r["series_name"]: r["count"] for r in df.groupBy("series_name").count().collect()}
    assert counts["price_day_ahead"] == 21 * 24 - 2
    assert counts["load_total"] == counts["fc_load"] == 21 * 24
    row = df.where("series_name = 'price_day_ahead'").orderBy("ts_ms").first()
    assert (row["ts_ms"], row["value"], row["filter_id"], row["region"]) == (START_MS, 50.0, 4169, "DE-LU")


def test_upsert_is_idempotent_and_updates_changed_values(spark, landing, tmp_path):
    path = str(tmp_path / "bronze")
    upsert_bronze(spark, read_landing(spark, str(landing)), path)
    upsert_bronze(spark, read_landing(spark, str(landing)), path)
    expected = 6 * 21 * 24 - 2  # 6 series, 2 price hours not published yet
    assert spark.read.format("delta").load(path).count() == expected

    # SMARD corrects a value -> the next load updates it instead of adding a row
    chunk = landing / "price_day_ahead" / f"{START_MS}.json"
    data = json.loads(chunk.read_text())
    data["series"][0][1] = 999.0
    chunk.write_text(json.dumps(data))
    upsert_bronze(spark, read_landing(spark, str(landing)), path)

    bronze = spark.read.format("delta").load(path)
    assert bronze.count() == expected
    first = bronze.where(f"series_name = 'price_day_ahead' AND ts_ms = {START_MS}").first()
    assert first["value"] == 999.0
    assert DeltaTable.forPath(spark, path).history().count() == 3
