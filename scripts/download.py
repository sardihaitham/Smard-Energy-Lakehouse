from datetime import datetime, timezone
from pathlib import Path

from smard_lakehouse.smard_client import SmardClient, download_to_landing

SINCE = int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)

if __name__ == "__main__":
    n = download_to_landing(SmardClient(), Path("data/landing"), since_ms=SINCE)
    print(f"wrote {n} files")
