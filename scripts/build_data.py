"""Build the small tables in data/ from the raw open data.

    python scripts/build_data.py --raw <folder with the downloads listed in DATA-LICENCES.md>

Takes about a minute on a laptop. Coordinates are British National Grid (EPSG:27700), in metres.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import pyreadr
import rasterio.features
import requests
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from school_no2.roads import KINDS, Roads  # noqa: E402

YEARS = (2023, 2024)
SQUARES = "NT NU NX NY NZ SD SE SH SJ SK SN SO SP SS ST SU SV SW SX SY SZ TA TF TG TL TM TQ TR TV".split()  # cover England
LEAVE_OUT = {"Welsh schools", "Universities", "Online provider", "Other types"}


def lines(geoms, kind=None, value=None) -> Roads:
    parts, owner = shapely.get_parts(shapely.force_2d(geoms), return_index=True)
    xy, line = shapely.get_coordinates(parts, return_index=True)
    first = np.flatnonzero(np.r_[True, np.diff(line) > 0])
    pick = lambda v: None if v is None else np.asarray(v)[owner]  # noqa: E731
    return Roads(np.round(xy), first, pick(kind), pick(value))


def read_roads(raw: Path) -> Roads:
    geoms, kinds = [], []
    for sq in SQUARES:
        g = pyogrio.read_dataframe(
            f"/vsizip/{raw}/os/oproad_essh_gb.zip/data/{sq}_RoadLink.shp",
            columns=["class", "formOfWay"],
            where="class IN ('Motorway','A Road','B Road')",
        )
        dual = g.formOfWay.str.contains("Dual|Collapsed", na=False)
        kind = np.select([g["class"] == "Motorway", (g["class"] == "A Road") & dual, g["class"] == "A Road"], [0, 1, 2], 3)
        geoms.append(g.geometry.to_numpy())
        kinds.append(kind.astype(np.int8))
    return lines(np.concatenate(geoms), np.concatenate(kinds))


def read_hub(raw: Path, kind: str, year: int) -> pd.DataFrame:
    f = json.loads((raw / f"air/hub/Nitrogen_Dioxide_annual_mean_{kind}_{year}.geojson").read_text())["features"]
    d = pd.DataFrame([x["properties"] for x in f])
    d["geometry"] = [shapely.geometry.shape(x["geometry"]) for x in f]
    return d


def read_background(raw: Path, year: int):
    """Defra's background map as a grid: value = grid[(n - n0) // 1000, (e - e0) // 1000]."""
    b = pd.read_csv(raw / f"air/pcm_{year}.csv", skiprows=5, na_values="MISSING").iloc[:, 1:4]
    b.columns = ["e", "n", "no2"]
    b = b[b.n < 700_000].dropna()
    grid = np.full((700, 700), np.nan, dtype=np.float32)
    grid[(b.n // 1000).astype(int), (b.e // 1000).astype(int)] = b.no2
    return grid


def read_monitors(raw: Path) -> pd.DataFrame:
    frames = []
    for year in YEARS:
        for kind, how in (("Fixed_Measurements", "analyser"), ("Supplementary_Measurements", "diffusion tube")):
            d = read_hub(raw, kind, year)
            d = d[d.country == "England"]
            tube = d.site_code.str.startswith("UUNN")
            frames.append(
                pd.DataFrame(
                    {"site": d.site_code, "name": d.site_name, "type": d.site_type, "area": d.la_name, "network": "Defra",
                     "method": np.where(tube, "diffusion tube", "analyser"), "year": year, "no2": d.value.astype(float),
                     "e": d.easting.astype(float), "n": d.northing.astype(float)}
                )
            )
        a = next(iter(pyreadr.read_r(raw / f"air/lmam_{year}.rds").values()))
        m = next(iter(pyreadr.read_r(raw / "air/lmam_meta.RData").values()))
        m = m[m.parameter == "NO2"].drop_duplicates("site_id").set_index("site_id")
        a = a[["code", "site", "NO2.mean", "NO2.capture"]].join(m[["latitude", "longitude", "location_type", "provider"]], on="code").dropna()
        # The owners of the London network say its data is not for commercial use, so it is left out here.
        a = a[(a.provider != "Londonair") & (a["NO2.capture"] >= 0.75)]
        e, n = Transformer.from_crs(4326, 27700, always_xy=True).transform(a.longitude, a.latitude)
        frames.append(
            pd.DataFrame(
                {"site": a.code, "name": a.site, "type": a.location_type, "area": a.provider, "network": "council", "method": "analyser",
                 "year": year, "no2": a["NO2.mean"], "e": e, "n": n}
            )
        )
    d = pd.concat(frames, ignore_index=True)
    d["setting"] = np.select(
        [d.type.str.contains("Traffic|Roadside|Kerbside"), d.type.str.contains("Background|Suburban|Industrial")], ["roadside", "background"], "unknown"
    )
    return d.round({"no2": 1, "e": 0, "n": 0}).sort_values(["network", "site", "year"]).reset_index(drop=True)


def read_schools(raw: Path) -> pd.DataFrame:
    g = pd.read_csv(raw / "air/gias.csv", encoding="latin-1", low_memory=False)
    g = g[g["EstablishmentStatus (name)"].str.startswith("Open") & ~g["EstablishmentTypeGroup (name)"].isin(LEAVE_OUT)]
    g = g[g.Easting > 1000]
    kind = np.select(
        [g["TypeOfEstablishment (name)"].str.contains("ndependent"), g["TypeOfEstablishment (name)"].str.contains("pecial")],
        ["Independent", "Special"], "State",
    )
    return pd.DataFrame(
        {"urn": g.URN, "name": g.EstablishmentName.str.strip(), "phase": g["PhaseOfEducation (name)"], "kind": kind, "council": g["LA (name)"],
         "region": g["GOR (name)"], "postcode": g.Postcode, "pupils": pd.to_numeric(g.NumberOfPupils, errors="coerce"),
         "free_meals_pct": pd.to_numeric(g.PercentageFSM, errors="coerce"), "e": g.Easting.astype(int), "n": g.Northing.astype(int)}
    ).sort_values("urn").reset_index(drop=True)


def england(raw: Path) -> np.ndarray:
    """A 250 m grid of England, row 0 in the south. The outline is fetched from ONS the first time."""
    path = raw / "ons/countries.geojson"
    if not path.exists():
        url = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/Countries_December_2025_Boundaries_UK_BGC/FeatureServer/0/query"
        r = requests.get(url, params={"where": "CTRY25CD='E92000001'", "outSR": 27700, "outFields": "CTRY25NM", "f": "geojson"}, timeout=120)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text)
    shape = pyogrio.read_dataframe(path).geometry.iloc[0]
    return rasterio.features.rasterize([(shape, 1)], (2800, 2800), transform=from_origin(0, 700_000, 250, 250), all_touched=True, dtype="uint8")[::-1].astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    raw = ap.parse_args().raw.resolve()
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    roads = read_roads(raw)
    roads.save(out / "main_roads.npz")
    print(f"{len(roads.first):,} main road lines:", {k: int((roads.kind == i).sum()) for i, k in enumerate(KINDS)})
    np.savez_compressed(out / "england.npz", england=england(raw))
    np.savez_compressed(out / "background.npz", **{f"y{y}": read_background(raw, y) for y in YEARS})
    for y in YEARS:
        d = read_hub(raw, "Modelled_Roadside", y)
        r = lines(shapely.simplify(d.geometry.to_numpy(), 2), value=d.value)
        r.save(out / f"modelled_roads_{y}.npz")
        print(f"{len(d):,} modelled roads in {y}, {len(r.first):,} lines")
    lat = np.load(raw / "air/s5p/no2_2024.npz")
    np.savez_compressed(out / "satellite.npz", lon=lat["lon"], lat=lat["lat"], **{f"y{y}": np.load(raw / f"air/s5p/no2_{y}.npz")["no2"] * 1e6 for y in YEARS})
    m = read_monitors(raw)
    # UK-AIR says the council-run data belong to many custodians, so those rows are used for testing but not published
    m[m.network == "Defra"].to_csv(out / "monitors.csv", index=False)
    (ROOT / "not_published").mkdir(exist_ok=True)
    m[m.network == "council"].to_csv(ROOT / "not_published/council_monitors.csv", index=False)
    print(m.groupby(["network", "year", "setting"]).size().to_string())
    s = read_schools(raw)
    s.to_csv(out / "schools.csv.gz", index=False)
    print(f"{len(s):,} schools, {s.pupils.sum():,.0f} pupils")
    for f in sorted(out.iterdir()):
        print(f"{f.name:28s} {f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
