"""Fetch Defra's published NO2 measurements and modelled roadside values from its compliance data hub.

    python scripts/fetch_monitors.py --out <folder>
"""

import argparse
import json
from pathlib import Path

import requests

BASE = "https://ukair.maps.rcdo.co.uk/ukairserver/rest/services/Hosted/"
LAYERS = [f"Nitrogen_Dioxide_annual_mean_{kind}_{year}" for year in (2022, 2023, 2024) for kind in ("Fixed_Measurements", "Supplementary_Measurements", "Modelled_Roadside")]


def fetch(name):
    url, rows, offset = f"{BASE}{name}/FeatureServer/0/query", [], 0
    while True:
        q = {"where": "1=1", "outFields": "*", "outSR": 27700, "f": "geojson", "resultOffset": offset, "resultRecordCount": 1000, "geometryPrecision": 0}
        r = requests.get(url, params=q, timeout=90)
        r.raise_for_status()
        got = r.json().get("features", [])
        rows += got
        offset += len(got)
        if len(got) < 1000:
            return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for name in LAYERS:
        rows = fetch(name)
        (out / f"{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": rows}))
        print(name, len(rows), flush=True)
