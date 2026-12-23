"""Average a year of Sentinel-5P tropospheric NO2 over England, from the public AWS bucket (no account needed).

    python scripts/fetch_s5p.py --year 2024 --out <file.npz>

Only the England window of each orbit is read. Pixels with a quality value of 0.75 or less are dropped, as the product's
user guide advises.
"""

import argparse
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import date, timedelta

import numpy as np
import rasterio
import requests
from rasterio.windows import from_bounds

BUCKET = "https://meeo-s5p.s3.amazonaws.com/"
WEST, SOUTH, EAST, NORTH, STEP = -6.6, 49.8, 2.0, 55.9, 0.05
LON = np.arange(WEST + STEP / 2, EAST, STEP)
LAT = np.arange(NORTH - STEP / 2, SOUTH, -STEP)
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1")


def orbits(day):
    r = requests.get(BUCKET, params={"list-type": 2, "prefix": f"COGT/OFFL/L2__NO2___/{day:%Y/%m/%d}/", "max-keys": 1000}, timeout=60)
    keys = [e.text for e in ET.fromstring(r.content).iter() if e.tag.endswith("}Key")]
    # England is crossed between about 10:30 and 14:30 UTC; the start time is up to 50 minutes earlier
    return [k for k in keys if k.endswith("tropospheric_column_4326.tif") and "095000" <= re.search(r"____\d{8}T(\d{6})", k).group(1) <= "143000"]


def window(key):
    out = []
    for k in (key, key.replace("nitrogendioxide_tropospheric_column", "qa_value")):
        with rasterio.open("/vsicurl/" + BUCKET + k) as r:
            col = np.floor((LON - r.transform.c) / r.transform.a).astype(int)
            row = np.floor((LAT - r.transform.f) / r.transform.e).astype(int)
            w = rasterio.windows.Window(col.min(), row.min(), np.ptp(col) + 1, np.ptp(row) + 1)
            a = r.read(1, window=w, boundless=True, fill_value=-9999).astype(float)
            out.append(a[np.ix_(row - row.min(), col - col.min())])
    no2, qa = out
    qa = qa * 0.01 if np.nanmax(qa) > 1.5 else qa
    return np.where((no2 > -900) & (qa > 0.75), no2, np.nan)


def one_day(day):
    got = []
    with rasterio.Env(**ENV):
        try:
            for k in orbits(day):
                got.append(window(k))
        except Exception as e:  # a missing orbit must not lose the year
            print(day, type(e).__name__, str(e)[:80], flush=True)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    days = [date(a.year, 1, 1) + timedelta(i) for i in range((date(a.year + 1, 1, 1) - date(a.year, 1, 1)).days)]
    total, n = np.zeros((len(LAT), len(LON))), np.zeros((len(LAT), len(LON)), int)
    with ThreadPoolExecutor(12) as ex:
        for grids in ex.map(one_day, days):
            for g in grids:
                ok = np.isfinite(g)
                total[ok] += g[ok]
                n[ok] += 1
    mean = np.where(n > 0, total / np.maximum(n, 1), np.nan)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, no2=mean.astype(np.float32), n=n.astype(np.int16), lon=LON, lat=LAT)
    print(a.year, "median good passes", int(np.median(n)), "mean column", float(np.nanmean(mean)))


if __name__ == "__main__":
    main()
