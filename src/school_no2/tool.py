"""The three questions this tool answers, as plain functions that return plain dictionaries.

``school``   what is the NO2 at this school, how sure are we, and how much of it comes from the roads beside it?
``council``  which schools in this council area should be looked at first?
``place``    what would it be at this spot, and how far back from the road should a new building go?
"""

from __future__ import annotations

import numpy as np
from pyproj import Transformer

from . import tables
from .roads import KINDS, nearest

LIMITS = {
    "who_guideline_10": "World Health Organization guideline (2021), annual mean 10 ug/m3",
    "who_interim_20": "WHO interim target 3, 20 ug/m3",
    "legal_40": "legal limit in England, 40 ug/m3",
}
ROAD_NAMES = dict(zip(KINDS, ("motorway", "dual carriageway A road", "A road", "B road")))
NOTE = (
    "Modelled annual mean for 2024 at one point per school, not a measurement. The model does not know how narrow a street is, and it "
    "does not see streets other than main roads at all. Any traffic count shown is for information and is not part of the estimate: "
    "adding counts was tested in several ways and did not make it better. Beside a very busy street, above all a narrow one with buses, "
    "the real figure can be up to twice as high. A diffusion tube at the school gate is the way to be sure."
)
COUNTS = {
    "measured": "counted in 2024 on what the road map shows as the same stretch",
    "estimated": "estimated for 2024 by the Department for Transport, not counted that year, on what the road map shows as the same stretch",
    "borrowed": "borrowed from elsewhere on the same road, so it may be well off",
    "none": "no 2024 figure on this road number within 10 km. The Department for Transport may hold an older one",
}
SLIP = "The nearest main road is a slip road. This figure is for the through road, not the slip road"


DISTANCE = (
    "Nearly all roadside monitors stand within 20 metres of the road, so how fast the figure falls further back is an assumption, not a "
    "tested result. Do not set a building line on it."
)


class NotFound(ValueError):
    """No school or place matches."""


def roads_beside(points, reach: float = 1000.0) -> list:
    """The nearest main road to each point and the traffic count that goes with it, or None where no main road is within reach.

    Vehicles a day are all motor vehicles in both directions, a yearly average for 2024, to the nearest 100 (10 below 1,000).
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    roads, counts, stations = tables.main_roads(), tables.road_counts(), tables.traffic_points()
    out = []
    for (e, n), d, line in zip(points, *nearest(roads, points, reach)[:2]):
        if line < 0:
            out.append(None)
            continue
        i, traffic = counts["point"][line], {"how": "none"}
        if i >= 0:
            c = stations.iloc[i]
            how = "borrowed" if counts["borrowed"][line] else "measured" if c.method_2024 == "counted" else "estimated"
            v = int(c.vehicles_2024)
            traffic = {"how": how, "vehicles_a_day": int(round(v, -2 if v >= 1000 else -1)), "road": c.road, "count_point": int(c.point),
                       "count_point_metres_away": int(round(np.hypot(c.e - e, c.n - n)))}
        slip = bool(counts["slip"][line])
        meaning = COUNTS[traffic["how"]] + (f". {SLIP}" if slip and i >= 0 else "")
        out.append({"kind": ROAD_NAMES[KINDS[roads.kind[line]]], "slip_road": slip, "metres": int(round(d)), "traffic": {**traffic, "meaning": meaning}})
    return out


def _row(r) -> dict:
    part = round(float(r.no2 - r.background), 1)
    return {
        "urn": int(r.urn),
        "school": r["name"],
        "phase": None if r.phase == "Not applicable" else r.phase,
        "council": r.council,
        "postcode": r.postcode if isinstance(r.postcode, str) else None,
        "pupils": None if np.isnan(r.pupils) else int(r.pupils),
        "no2": float(r.no2),
        "likely_range": [float(r.low), float(r.high)],
        "from_background": float(r.background),
        "from_main_roads_nearby": part,
        "chance_above": {k: round(float(r[k]), 2) for k in LIMITS},
    }


def school(query: str, council: str | None = None) -> dict:
    """One school by its number (URN), postcode or name. Several matches come back as a short list to choose from."""
    s = tables.schools()
    q = " ".join(str(query).replace("\u2019", "'").split())
    if len(q) < 3:
        raise NotFound("Give a school's name, postcode or number (URN).")
    if q.isdigit():
        hit = s[s.urn == int(q)]
    else:
        pc = q.replace(" ", "").upper()
        hit = s[s.postcode.fillna("").str.replace(" ", "") == pc]
        if hit.empty:
            names = s.name.str.replace("\u2019", "'")
            hit = s[names.str.lower() == q.lower()]
        if hit.empty:
            hit = s[names.str.contains(q, case=False, regex=False)]
    if council:
        hit = hit[hit.council.str.lower() == council.strip().lower()]
    if hit.empty:
        raise NotFound(f"no school in the table matches {q}. It covers schools open in England in December 2026 that have a position in the register.")
    if len(hit) > 1:
        rows = [{"urn": int(r.urn), "school": r["name"], "council": r.council, "postcode": r.postcode, "no2": float(r.no2)} for _, r in hit.head(20).iterrows()]
        return {"matches": len(hit), "choose_one": rows}
    r = hit.iloc[0]
    return {**_row(r), "nearest_main_road": roads_beside([[r.e, r.n]])[0], "limits": LIMITS, "note": NOTE}


def _council(name: str) -> str:
    names = tables.schools().council.unique()
    for c in names:
        if c.lower() == name.strip().lower():
            return c
    near = [c for c in names if name.strip().lower() in c.lower()]
    raise NotFound(f"{name} is not a council area in the schools register." + (f" Did you mean {', '.join(sorted(near)[:5])}?" if near else ""))


def council(name: str, top: int = 10) -> dict:
    """A council area's schools, those with the highest NO2 first. ``top`` is how many to list, 1 to 200."""
    if not 1 <= int(top) <= 200:
        raise NotFound("top must be between 1 and 200")
    s = tables.schools()
    c = _council(name)
    d = s[s.council == c].sort_values(["no2", "urn"], ascending=[False, True])
    first = d.head(int(top))
    return {
        "council": c,
        "schools": len(d),
        "pupils": int(d.pupils.sum()),
        "mean_no2": round(float(d.no2.mean()), 1),
        "estimated_above": {k: int((d.no2 > float(k.rsplit("_", 1)[1])).sum()) for k in LIMITS},
        "highest": [{**_row(r), "nearest_main_road": road} for (_, r), road in zip(first.iterrows(), roads_beside(first[["e", "n"]].to_numpy(float)))],
        "limits": LIMITS,
        "note": NOTE,
    }


def _to_grid(x: float, y: float) -> tuple[float, float]:
    """Accept easting and northing, or latitude and longitude."""
    if 49 <= x <= 56 and -7 <= y <= 2.5:
        return Transformer.from_crs(4326, 27700, always_xy=True).transform(y, x)
    return float(x), float(y)


def _estimate(points):
    m = tables.model()
    x, b = tables.inputs(points)
    part = m.road_part(x)
    b = m.corrected(b)
    est = b + part
    lo, hi = m.range(est, part)
    return est, b, lo, hi, {k: m.chance_above(float(k.rsplit("_", 1)[1]), est, part) for k in LIMITS}


def place(x: float, y: float) -> dict:
    """NO2 at any spot in England, and how it falls with distance from the nearest main road.

    ``x, y`` are easting and northing in metres, or latitude and longitude in degrees.
    """
    e, n = _to_grid(x, y)
    if not tables.in_england([[e, n]])[0]:
        raise NotFound(f"{x}, {y} is not in England. Give easting and northing in metres, or latitude then longitude.")
    est, b, lo, hi, chance = _estimate([[e, n]])
    if not np.isfinite(est[0]):
        raise NotFound(f"Defra's background map has no value at {x}, {y}")
    out = {
        "easting": int(round(e)),
        "northing": int(round(n)),
        "no2": round(float(est[0]), 1),
        "likely_range": [round(float(lo[0]), 1), round(float(hi[0]), 1)],
        "from_background": round(float(b[0]), 1),
        "from_main_roads_nearby": round(float(est[0] - b[0]), 1),
        "chance_above": {k: round(float(v[0]), 2) for k, v in chance.items()},
    }
    d, line, foot = nearest(tables.main_roads(), [[e, n]], 300)
    if line[0] >= 0 and d[0] > 0.5:
        away = (np.array([e, n]) - foot[0]) / d[0]
        steps = np.array([5, 10, 20, 30, 50, 75, 100])
        v = _estimate(foot[0] + steps[:, None] * away)[0]
        out["nearest_main_road"] = roads_beside([[e, n]], 300)[0]
        out["no2_by_metres_from_that_road"] = {int(s): round(float(a), 1) for s, a in zip(steps, v)}
    return {**out, "limits": LIMITS, "note": f"{NOTE.replace(' at one point per school', '')} {DISTANCE}"}


__all__ = ["school", "council", "place", "NotFound", "LIMITS"]
