"""Fetch the traffic counts, and the road map that carries the road numbers needed to use them.

    python scripts/fetch_traffic.py --raw <folder>

Writes traffic/aadf.zip (Department for Transport, average vehicles a day at each count point), os/oproad_essh_gb.zip (OS Open Roads,
about 590 MB) and the council-run monitor summaries that the test uses. Files that are already there are left alone. Give the folder's
full path: a relative one starts from wherever the program is run.
"""

import argparse
import hashlib
import zipfile
from pathlib import Path

import requests

LMAM = "https://uk-air.defra.gov.uk/openair/LMAM/R_data/"
FILES = {
    "traffic/aadf.zip": "https://storage.googleapis.com/dft-statistics/road-traffic/downloads/data-gov-uk/dft_traffic_counts_aadf.zip",
    "air/lmam_2023.rds": LMAM + "summary_annual_LMAM_2023.rds",
    "air/lmam_2024.rds": LMAM + "summary_annual_LMAM_2024.rds",
    "air/lmam_meta.RData": LMAM + "LMAM_metadata.RData",
    "os/oproad_essh_gb.zip": "https://api.os.uk/downloads/v1/products/OpenRoads/downloads?area=GB&format=ESRI%C2%AE+Shapefile&redirect",
}


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    done, told = 0, 0
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
                done += len(block)
                if done - told >= 50e6:
                    told = done
                    print(f"  {done / 1e6:.0f} MB", flush=True)
    part.rename(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    raw = ap.parse_args().raw
    for name, url in FILES.items():
        path = raw / name
        if not path.exists():
            print("fetching", name, flush=True)
            fetch(url, path)
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        print(f"{name}: {path.stat().st_size / 1e6:.2f} MB, md5 {md5}", flush=True)
        if path.suffix == ".zip":
            names = zipfile.ZipFile(path).namelist()
            print(f"  {len(names)} files inside, such as {names[:3]}", flush=True)
