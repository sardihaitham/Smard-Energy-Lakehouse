import json

from smard_lakehouse import smard_client
from smard_lakehouse.smard_client import SmardClient, download_to_landing


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    """Stands in for requests.Session: no network in tests."""

    def __init__(self):
        self.urls = []

    def get(self, url, timeout):
        self.urls.append(url)
        if url.endswith("index_hour.json"):
            return FakeResponse({"timestamps": [1000, 2000, 3000]})
        ts = int(url.rsplit("_", 1)[1].removesuffix(".json"))
        return FakeResponse({"series": [[ts, 1.0]]})


def test_urls_follow_smard_pattern():
    session = FakeSession()
    client = SmardClient(session=session)
    client.index(4169, "DE-LU")
    client.chunk(4169, "DE-LU", 1000)
    assert session.urls == [
        "https://www.smard.de/app/chart_data/4169/DE-LU/index_hour.json",
        "https://www.smard.de/app/chart_data/4169/DE-LU/4169_DE-LU_hour_1000.json",
    ]


def test_download_is_incremental(tmp_path, monkeypatch):
    monkeypatch.setattr(smard_client, "SERIES", {"price_day_ahead": (4169, "DE-LU")})
    session = FakeSession()
    client = SmardClient(session=session)

    assert download_to_landing(client, tmp_path) == 3  # first run: everything
    assert json.loads((tmp_path / "price_day_ahead" / "1000.json").read_text())["series"] == [[1000, 1.0]]

    # second run: only the newest chunk is fetched again (it may still be filling up)
    assert download_to_landing(client, tmp_path) == 1


def test_since_filter(tmp_path, monkeypatch):
    monkeypatch.setattr(smard_client, "SERIES", {"price_day_ahead": (4169, "DE-LU")})
    assert download_to_landing(SmardClient(session=FakeSession()), tmp_path, since_ms=2000) == 2
