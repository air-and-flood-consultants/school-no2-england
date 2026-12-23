"""Give every main road line the traffic count that fits it best, and say how good that fit is.

    python scripts/fetch_traffic.py --raw <folder>
    python scripts/build_traffic.py --raw <folder>

Reads the Department for Transport's average daily flow (all motor vehicles, both directions, 2024 or earlier) and OS Open Roads. Each
line takes the nearest count point with the same road number, within 10 km. Writes:

data/traffic_points.csv.gz   the count points used in England, with vehicles a day in 2023 and 2024 and how DfT got them
data/road_counts.npz         for each line of main_roads.npz: which count point, whether it is the same stretch, and its share

It also writes not_published/council_monitors.csv, which the test needs, when that is missing.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import shapely
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import pyreadr  # noqa: F401
except ImportError:  # build_data.py asks for it by this name
    import read_r

    sys.modules["pyreadr"] = read_r
import build_data  # noqa: E402
from school_no2.roads import KINDS, Roads  # noqa: E402

YEARS = (2023, 2024)
REACH = 10_000.0


def read_square(job):
    raw, sq = job
    g = pyogrio.read_dataframe(
        f"/vsizip/{raw}/os/oproad_essh_gb.zip/data/{sq}_RoadLink.shp",
        columns=["class", "formOfWay", "roadNumber", "name1"],
        where="class IN ('Motorway','A Road','B Road')",
    )
    return pd.DataFrame({"class": g["class"], "form": g.formOfWay, "number": g.roadNumber, "street": g.name1,
                         "wkb": shapely.to_wkb(shapely.force_2d(g.geometry.to_numpy()))})


def numbered_roads(raw: Path) -> pd.DataFrame:
    """Every motorway, A and B road link, in the order build_data.py reads them. Kept in the data folder after the first run."""
    cache = raw / "traffic/main_road_links.parquet"
    if not cache.exists():
        with ProcessPoolExecutor(2) as pool:
            frames = list(pool.map(read_square, [(raw, sq) for sq in build_data.SQUARES]))
        pd.concat(frames, ignore_index=True).to_parquet(cache)
    return pd.read_parquet(cache)


def count_points(raw: Path) -> pd.DataFrame:
    """One row per count point: vehicles a day and method in each year. Minor roads without a number (C and U) are left out."""
    c = pd.read_csv(raw / "traffic/aadf.zip", low_memory=False)
    c["road_name"] = c.road_name.replace({"M6(T)": "M6TOLL"})
    c = c[c.year.isin(YEARS) & c.road_name.str.match(r"^[AMB]\d") & (c.all_motor_vehicles > 0)]
    c = c.sort_values("year")
    last = c.groupby("count_point_id").tail(1).set_index("count_point_id")
    p = last[["road_name", "easting", "northing", "link_length_km", "region_name"]].copy()
    for y in YEARS:
        k = c[c.year == y].set_index("count_point_id")
        p[f"vehicles_{y}"], p[f"method_{y}"] = k.all_motor_vehicles, k.estimation_method
    # a point missing in one of the two years lends its other year, marked as an estimate
    for y, other in (YEARS, YEARS[::-1]):
        gap = p[f"vehicles_{y}"].isna()
        p.loc[gap, f"vehicles_{y}"], p.loc[gap, f"method_{y}"] = p.loc[gap, f"vehicles_{other}"], "Estimated"
    return p.sort_index().reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    raw = ap.parse_args().raw.resolve()
    t = time.time()
    say = lambda *a: print(f"[{time.time() - t:3.0f} s]", *a, flush=True)  # noqa: E731

    links = numbered_roads(raw)
    geoms = shapely.from_wkb(links.wkb.to_numpy())
    dual = links.form.str.contains("Dual|Collapsed", na=False)
    kind = np.select([links["class"] == "Motorway", (links["class"] == "A Road") & dual, links["class"] == "A Road"], [0, 1, 2], 3).astype(np.int8)
    parts, owner = shapely.get_parts(geoms, return_index=True)
    old, new = Roads.load(ROOT / "data/main_roads.npz"), build_data.lines(geoms, kind)
    same = len(old.first) == len(new.first) and np.array_equal(old.xy, new.xy) and np.array_equal(old.first, new.first) and np.array_equal(old.kind, new.kind)
    say(f"{len(links):,} links, {len(new.first):,} lines; the same as the published main_roads.npz: {same}")
    if not same:
        raise SystemExit("the road map is a different release: run build_data.py first")
    print(pd.crosstab(links.form, kind).to_string())

    p = count_points(raw)
    say(f"{len(p):,} count points in Great Britain")
    print(p.road_name.str[0].value_counts().to_dict(), "stretch length missing:", p.link_length_km.isna().groupby(p.road_name.str[0]).sum().to_dict())
    number = links.number.str.upper().str.replace(" ", "").to_numpy()[owner]
    known = set(number)
    lost = p[~p.road_name.isin(known) & ~p.region_name.isin(["Scotland", "Wales"])]
    print(f"{len(lost)} points in England on a number the road map does not have:", lost.road_name.value_counts().head(12).to_dict())

    middle = shapely.get_coordinates(shapely.line_interpolate_point(parts, 0.5, normalized=True))
    point, away = np.full(len(parts), -1), np.full(len(parts), np.inf)
    lines_of, points_of = pd.Series(np.arange(len(parts))).groupby(number).indices, p.groupby("road_name").indices
    for name in lines_of.keys() & points_of.keys():
        i, j = lines_of[name], points_of[name]
        d, k = cKDTree(p.loc[j, ["easting", "northing"]].to_numpy(float)).query(middle[i], distance_upper_bound=REACH)
        ok = np.isfinite(d)
        point[i[ok]], away[i[ok]] = j[k[ok]], d[ok]
    # a point stands on its own stretch, so a line further away than the stretch is long must be on another one. DfT gives no
    # length for B roads: there we call it the same stretch within 500 m
    reach = p.link_length_km.fillna(0.5).to_numpy()[point] * 1000
    borrowed = (point >= 0) & (away > np.maximum(reach, 100))
    form = links.form.to_numpy()[owner]
    share = np.where(np.isin(form, ["Dual Carriageway", "Slip Road"]) | ((kind[owner] == 0) & (form != "Collapsed Dual Carriageway")), 0.5, 1.0)
    say("lines matched")

    used = np.unique(point[point >= 0])
    back = np.full(len(p), -1)
    back[used] = np.arange(len(used))
    p = p.iloc[used].reset_index(drop=True)
    point = np.where(point >= 0, back[point], -1)
    method = p.method_2024.to_numpy()[point]
    how = np.select([point < 0, borrowed, method == "Counted"], ["none", "borrowed", "measured"], "estimated")
    print(pd.crosstab(np.array(KINDS)[kind[owner]], how).to_string())
    out = p.rename(columns={"count_point_id": "point", "road_name": "road", "easting": "e", "northing": "n", "link_length_km": "stretch_km"}).drop(columns="region_name")
    for y in YEARS:
        out[f"vehicles_{y}"] = out[f"vehicles_{y}"].astype(int)
        out[f"method_{y}"] = np.where(out[f"method_{y}"] == "Counted", "counted", "estimated")
    out.to_csv(ROOT / "data/traffic_points.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    np.savez_compressed(ROOT / "data/road_counts.npz", point=point.astype(np.int32), borrowed=borrowed, share=(share * 2).astype(np.int8))
    for f in ("traffic_points.csv.gz", "road_counts.npz"):
        print(f"{f}: {(ROOT / 'data' / f).stat().st_size / 1e6:.2f} MB")

    council = ROOT / "not_published/council_monitors.csv"
    if not council.exists():
        m = build_data.read_monitors(raw)
        old = pd.read_csv(ROOT / "data/monitors.csv")
        new = m[m.network == "Defra"].reset_index(drop=True)
        a, b = (d.sort_values(["site", "year", "method"]).reset_index(drop=True) for d in (old, new))
        print(f"Defra monitors: {len(old)} published, {len(new)} fetched now; the same readings: {len(a) == len(b) and np.allclose(a.no2, b.no2) and (a.site == b.site).all()}")
        council.parent.mkdir(exist_ok=True)
        m[m.network == "council"].to_csv(council, index=False)
        print(m.groupby(["network", "year", "setting"]).size().to_string())
    say("done")


if __name__ == "__main__":
    main()
