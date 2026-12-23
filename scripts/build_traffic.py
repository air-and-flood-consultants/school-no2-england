"""Give every main road line the traffic count that fits it best, and say how good that fit is.

    python scripts/fetch_traffic.py --raw <folder>
    python scripts/build_traffic.py --raw <folder>

Reads the Department for Transport's average daily flow (all motor vehicles, both directions, points with a 2024 figure) and OS Open
Roads. A count holds from one junction with another main road to the next, so the road map is cut at those junctions. Each line takes the
nearest count point on its own piece of road. Without one it borrows the nearest on the same road number, within 10 km. Writes:

data/traffic_points.csv.gz   the count points used, with vehicles a day in 2023 and 2024 and how DfT got them. Blank: DfT has none
data/road_counts.npz         for each line of main_roads.npz: its count point, whether that is borrowed, its share, and if it is a slip road
results/traffic_match.json   how often the match agrees with the junctions DfT names

It also writes two files the test needs to not_published/: council_monitors.csv, when that is missing, and straight_line_match.npz, a
plainer match by distance alone.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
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
from school_no2 import tables  # noqa: E402
from school_no2.roads import KINDS, Roads, nearest  # noqa: E402

YEARS = (2023, 2024)
REACH = 10_000.0
B_STRETCH = 500.0  # DfT gives no length for B roads
SNAP = 100.0  # a count point further than this from any line of its road has no piece of its own
SIDE = 60.0  # the two sides of a dual carriageway are closer than this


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
    """One row per count point with a 2024 figure. A year DfT has no figure for stays blank. Minor roads without a number (C and U) are left out."""
    c = pd.read_csv(raw / "traffic/aadf.zip", low_memory=False)
    c["road_name"] = c.road_name.replace({"M6(T)": "M6TOLL"})
    c = c[c.year.isin(YEARS) & c.road_name.str.match(r"^[AMB]\d") & (c.all_motor_vehicles > 0)]
    year = {y: c[c.year == y].set_index("count_point_id") for y in YEARS}
    p = year[2024][["road_name", "easting", "northing", "link_length_km", "region_name", "start_junction_road_name", "end_junction_road_name"]].copy()
    for y in YEARS:
        p[f"vehicles_{y}"], p[f"method_{y}"] = year[y].all_motor_vehicles, year[y].estimation_method
    print("count points with a 2023 figure and none for 2024, left out:", len(year[2023].index.difference(p.index)))
    return p.sort_index().reset_index()


def groups(a, b, n):
    """Number the groups that the pairs (a, b) tie together among n things."""
    return connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), (n, n)), directed=False)[1]


def pieces(parts, number, major, form):
    """Cut every road where a motorway or A road of another number meets it. Lines with the same answer are on the same piece.

    A roundabout is one junction. A slip road carries the junction to both of the roads it joins, so a motorway is cut at its
    interchanges though nothing crosses it on the level. The two sides of a dual carriageway are put back together where they run
    side by side for most of their length. Also returns the numbers of the roads that meet each piece where it was cut.
    """
    n = len(parts)
    xy, line = shapely.get_coordinates(parts, return_index=True)
    first = np.flatnonzero(np.r_[True, np.diff(line) > 0])
    last = np.r_[first[1:], len(xy)] - 1
    _, node = np.unique(np.round(xy[np.r_[first, last]]).astype(np.int64), axis=0, return_inverse=True)
    node = node.ravel()
    ring, slip = form == "Roundabout", form == "Slip Road"
    a, b = node[:n], node[n:]
    junction = groups(a[ring], b[ring], node.max() + 1)
    a, b = junction[a], junction[b]
    names, num = np.unique(number, return_inverse=True)
    spots = junction.max() + 1

    meets = pd.DataFrame({"spot": np.r_[a[major], b[major]], "num": np.r_[num[major], num[major]]}).drop_duplicates()
    ramp = groups(a[slip], b[slip], spots)  # spots tied together by slip roads
    on = np.unique(np.r_[a[slip], b[slip]])
    via = pd.DataFrame({"spot": on, "ramp": ramp[on]})
    carried = via.merge(via.merge(meets, on="spot")[["ramp", "num"]].drop_duplicates(), on="ramp")[["spot", "num"]]
    meets = pd.concat([meets, carried]).drop_duplicates()
    key = lambda spot, k: spot.astype(np.int64) * len(names) + k  # noqa: E731
    held, count = np.sort(key(meets.spot.to_numpy(), meets.num.to_numpy())), np.bincount(meets.spot, minlength=spots)

    def cut(spot):
        k = key(spot, num)
        i = np.minimum(np.searchsorted(held, k), len(held) - 1)
        return count[spot] - (held[i] == k) > 0

    ends = np.r_[a, b]
    whole = ~np.r_[cut(a), cut(b)]
    who = np.tile(np.arange(n), 2)
    _, tie = np.unique(key(ends, np.tile(num, 2))[whole], return_inverse=True)
    piece = groups(who[whole], n + tie.ravel(), n + tie.max() + 1)[:n]

    side = np.flatnonzero(form == "Dual Carriageway")
    walk = shapely.segmentize(parts[side], 50)
    spot, of = shapely.get_coordinates(walk, return_index=True)
    of = side[of]
    pairs = []
    for i in pd.Series(np.arange(len(of))).groupby(num[of]).indices.values():
        j = cKDTree(spot[i]).query_pairs(SIDE, output_type="ndarray")
        j = i[np.vstack([j, j[:, ::-1]])]
        pairs.append(j[piece[of[j[:, 0]]] != piece[of[j[:, 1]]]])
    pairs = np.vstack(pairs)
    beside = pd.DataFrame({"i": pairs[:, 0], "to": piece[of[pairs[:, 1]]]}).drop_duplicates()
    size = np.bincount(piece[of], minlength=piece.max() + 1)
    t = beside.assign(at=piece[of[beside.i]]).groupby(["at", "to"]).size().reset_index(name="near")
    t = t[(t.near > size[t["at"]] / 2) & (size[t["at"]] >= 4)]
    both = t.merge(t, left_on=["at", "to"], right_on=["to", "at"])
    piece = groups(both.at_x.to_numpy(), both.to_x.to_numpy(), piece.max() + 1)[piece]

    met = pd.DataFrame({"spot": ends[~whole], "piece": piece[who[~whole]], "own": num[who[~whole]]}).drop_duplicates().merge(meets, on="spot")
    met = met[met.num != met.own]
    return piece, met.groupby("piece").num.agg(lambda v: set(names[v])).to_dict()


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

    p = count_points(raw)
    say(f"{len(p):,} count points in Great Britain")
    number = links.number.str.upper().str.replace(" ", "").to_numpy(dtype=object)[owner]
    form, major = links.form.to_numpy(dtype=object)[owner], (kind[owner] < 3)
    lost = p[~p.road_name.isin(set(number)) & ~p.region_name.isin(["Scotland", "Wales"])]
    print(f"{len(lost)} points in England on a number the road map does not have:", lost.road_name.value_counts().head(12).to_dict())

    piece, met = pieces(parts, number, major, form)
    say(f"roads cut into {piece.max() + 1:,} pieces")

    # which piece does each count point stand on?
    spot = shapely.points(p[["easting", "northing"]].to_numpy(float))
    i, j = shapely.STRtree(parts).query(spot, predicate="dwithin", distance=SNAP)
    ok = (p.road_name.to_numpy()[i] == number[j]) & (form[j] != "Slip Road")
    near = pd.DataFrame({"i": i[ok], "j": j[ok], "d": shapely.distance(spot[i[ok]], parts[j[ok]])}).sort_values(["i", "d", "j"]).drop_duplicates("i")
    stands = np.full(len(p), -1)
    stands[near.i] = piece[near.j]
    say(f"{(stands < 0).sum()} count points stand more than {SNAP:.0f} m from any line of their road")

    middle = shapely.get_coordinates(shapely.line_interpolate_point(parts, 0.5, normalized=True))
    slip = form == "Slip Road"
    where = p[["easting", "northing"]].to_numpy(float)
    reach = np.maximum(p.link_length_km.fillna(B_STRETCH / 1000).to_numpy() * 1000, 100)
    closest, gap = np.full(len(parts), -1), np.full(len(parts), np.inf)
    lines_of, points_of = pd.Series(np.arange(len(parts))).groupby(number).indices, p.groupby("road_name").indices
    for name in lines_of.keys() & points_of.keys():
        i, j = lines_of[name], points_of[name]
        d, k = cKDTree(where[j]).query(middle[i], distance_upper_bound=REACH)
        ok = np.isfinite(d)
        closest[i[ok]], gap[i[ok]] = j[k[ok]], d[ok]
    own = np.full(len(parts), -1)
    pair = pd.DataFrame({"line": np.flatnonzero(~slip), "piece": piece[~slip]}).merge(
        pd.DataFrame({"point": np.flatnonzero(stands >= 0), "piece": stands[stands >= 0]}), on="piece")
    pair["d"] = np.hypot(*(middle[pair.line] - where[pair.point]).T)
    # a point stands on its own stretch, so a line further away than the stretch is long must be on another one
    pair = pair[pair.d <= reach[pair.point]].sort_values(["line", "d", "point"]).drop_duplicates("line")
    own[pair.line] = pair.point
    point = np.where(own >= 0, own, closest)
    borrowed = (point >= 0) & (own < 0)
    by_distance = (closest >= 0) & (gap > reach[closest])
    share = np.where(np.isin(form, ["Dual Carriageway", "Slip Road"]) | ((kind[owner] == 0) & (form != "Collapsed Dual Carriageway")), 0.5, 1.0)
    say("lines matched")

    # DfT names the roads at both ends of a stretch. Do they meet the piece of road the count was given to?
    numbers = lambda v: set(re.findall(r"\b[AM]\d+(?:\(M\))?", v if isinstance(v, str) else ""))  # noqa: E731
    named = [numbers(a) | numbers(b) for a, b in zip(p.start_junction_road_name, p.end_junction_road_name)]
    pts = tables.schools()[["e", "n"]].to_numpy(float)
    line = nearest(old, pts)[1]
    line = line[line >= 0]

    def agree(pick, far):
        seen = [named[pick[k]] - {number[k]} <= met.get(piece[k], set()) for k in line if pick[k] >= 0 and not far[k] and major[k] and named[pick[k]] - {number[k]}]
        return {"schools": len(seen), "agree": round(float(np.mean(seen)), 3)}

    check = {
        "what": "schools whose nearest main road is an A road or motorway with a count on its own stretch: does every A road or motorway DfT names at the ends of that stretch meet this piece of road on the map?",
        "matched_along_the_road": agree(point, borrowed), "matched_by_distance_alone": agree(closest, by_distance),
        "schools_nearest_a_slip_road_with_a_count": int((slip[line] & (point[line] >= 0)).sum()),
        "schools_given_another_count_point_than_the_nearest": int((point[line] != closest[line]).sum()),
    }
    (ROOT / "results/traffic_match.json").write_text(json.dumps(check, indent=2) + "\n")
    print(json.dumps(check, indent=2))

    (ROOT / "not_published").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "not_published/straight_line_match.npz", has=closest >= 0, **{f"v{y}": p[f"vehicles_{y}"].to_numpy(float)[closest] for y in YEARS})

    used = np.unique(point[point >= 0])
    back = np.full(len(p), -1)
    back[used] = np.arange(len(used))
    p = p.iloc[used].reset_index(drop=True)
    point = np.where(point >= 0, back[point], -1)
    how = np.select([point < 0, borrowed, p.method_2024.to_numpy()[point] == "Counted"], ["none", "borrowed", "measured"], "estimated")
    print(pd.crosstab(np.array(KINDS)[kind[owner]], how).to_string())
    out = p.rename(columns={"count_point_id": "point", "road_name": "road", "easting": "e", "northing": "n", "link_length_km": "stretch_km"})
    out = out.drop(columns=["region_name", "start_junction_road_name", "end_junction_road_name"])
    for y in YEARS:
        out[f"vehicles_{y}"] = out[f"vehicles_{y}"].astype("Int64")
        out[f"method_{y}"] = out[f"method_{y}"].str.lower()
    print("points with no 2023 figure:", int(out.vehicles_2023.isna().sum()), "| methods:", out.method_2024.value_counts().to_dict())
    out.to_csv(ROOT / "data/traffic_points.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    np.savez_compressed(ROOT / "data/road_counts.npz", point=point.astype(np.int32), borrowed=borrowed, share=(share * 2).astype(np.int8), slip=slip)
    for f in ("traffic_points.csv.gz", "road_counts.npz"):
        print(f"{f}: {(ROOT / 'data' / f).stat().st_size / 1e6:.2f} MB")

    council = ROOT / "not_published/council_monitors.csv"
    if not council.exists():
        m = build_data.read_monitors(raw)
        old = pd.read_csv(ROOT / "data/monitors.csv")
        new = m[m.network == "Defra"].reset_index(drop=True)
        a, b = (d.sort_values(["site", "year", "method"]).reset_index(drop=True) for d in (old, new))
        print(f"Defra monitors: {len(old)} published, {len(new)} fetched now; the same readings: {len(a) == len(b) and np.allclose(a.no2, b.no2) and (a.site == b.site).all()}")
        m[m.network == "council"].to_csv(council, index=False)
        print(m.groupby(["network", "year", "setting"]).size().to_string())
    say("done")


if __name__ == "__main__":
    main()
