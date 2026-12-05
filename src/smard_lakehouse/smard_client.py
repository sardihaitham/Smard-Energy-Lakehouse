"""Minimal client for the SMARD (Bundesnetzagentur) chart_data API."""
from __future__ import annotations

import json
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter, Retry

BASE_URL = "https://www.smard.de/app/chart_data"

# name -> (filter id, region)
SERIES = {
    "price_day_ahead": (4169, "DE-LU"),
    "load_total": (410, "DE"),
    "gen_solar": (4068, "DE"),
    "gen_wind_onshore": (4067, "DE"),
    "gen_wind_offshore": (1225, "DE"),
    "gen_lignite": (1223, "DE"),
    "gen_hard_coal": (4069, "DE"),
    "gen_gas": (4071, "DE"),
    "gen_biomass": (4066, "DE"),
    "gen_hydro": (1226, "DE"),
    # TSO day-ahead forecasts: published before the auction, so they are fair forecast features
    "fc_load": (411, "DE"),
    "fc_wind_onshore": (123, "DE"),
    "fc_wind_offshore": (3791, "DE"),
    "fc_solar": (125, "DE"),
}


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


class SmardClient:
    def __init__(self, resolution: str = "hour", session: requests.Session | None = None):
        self.resolution = resolution
        self.session = session or _session()

    def index(self, filter_id: int, region: str) -> list[int]:
        url = f"{BASE_URL}/{filter_id}/{region}/index_{self.resolution}.json"
        r = self.session.get(url, timeout=30)
        r.raise_for_status()
        return r.json()["timestamps"]

    def chunk(self, filter_id: int, region: str, ts: int) -> dict:
        url = f"{BASE_URL}/{filter_id}/{region}/{filter_id}_{region}_{self.resolution}_{ts}.json"
        r = self.session.get(url, timeout=30)
        r.raise_for_status()
        return r.json()


def download_to_landing(client: SmardClient, landing_dir: Path, since_ms: int = 0) -> int:
    """Save raw chunks as JSON files.

    Incremental: skips files already on disk, but always re-downloads the newest
    chunk of each series, because it is still filling up.
    """
    written = 0
    for name, (fid, region) in SERIES.items():
        out = landing_dir / name
        out.mkdir(parents=True, exist_ok=True)
        stamps = [t for t in client.index(fid, region) if t >= since_ms]
        for i, ts in enumerate(stamps):
            path = out / f"{ts}.json"
            if path.exists() and i < len(stamps) - 1:
                continue
            path.write_text(json.dumps(client.chunk(fid, region, ts)))
            written += 1
        print(f"{name}: {len(stamps)} chunks")
    return written
