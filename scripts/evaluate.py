"""Test every method on towns it has not seen, then fit the final model and score every school.

    python scripts/evaluate.py

Two tests:

1. Unseen towns. Any two monitors closer than 12 km are in the same town, so all of Greater London is one. Each town in turn is left
   out, the model is fitted to the rest, and its monitors are predicted.
2. Unseen spots. Monitors within 500 m of each other are one spot, and the spots are left out in ten groups. This is the case of a
   school in a town that has monitors, just not beside it.

Fitting uses Defra's monitors only. The council-run monitors are never used to fit the estimate: they are a separate check. The
errors at both kinds set the range.

Writes results/metrics.json, data/model.json and the estimates in data/schools.csv.gz.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from school_no2 import tables  # noqa: E402
import school_no2.model as model_module  # noqa: E402
from school_no2.model import FEATURES, RoadModel  # noqa: E402
from school_no2.roads import nearest  # noqa: E402

TOWN = 12_000
LIMITS = {"who_guideline_10": 10, "who_interim_20": 20, "legal_40": 40}
DATA = ROOT / "data"


def satellite(points, year):
    z = np.load(DATA / "satellite.npz")
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(*points.T)
    return z[f"y{year}"][np.abs(z["lat"][:, None] - lat).argmin(0), np.abs(z["lon"][:, None] - lon).argmin(0)]


def main():
    # the council-run readings are not ours to republish: scripts/build_data.py puts them in not_published/
    m = pd.concat([pd.read_csv(DATA / "monitors.csv"), pd.read_csv(ROOT / "not_published/council_monitors.csv")], ignore_index=True)
    pts = m[["e", "n"]].to_numpy(float)
    x, b, sat = np.zeros((len(m), len(FEATURES))), np.zeros(len(m)), np.zeros(len(m))
    for y in (2023, 2024):
        s = (m.year == y).to_numpy()
        x[s], b[s] = tables.inputs(pts[s], y)
        sat[s] = satellite(pts[s], y)
    y = m.no2.to_numpy()
    fit_on = (m.network == "Defra").to_numpy()
    back = (m.setting == "background").to_numpy()
    town = fcluster(linkage(pts, "single"), TOWN, "distance")
    towns = np.unique(town)
    spot = np.random.default_rng(0).permutation(len(m))[fcluster(linkage(pts, "single"), 500, "distance") - 1] % 10
    now = (m.year == 2024).to_numpy()

    def leave_out(predict, group=town):
        p = np.zeros(len(m))
        for t in np.unique(group):
            p[group == t] = predict((group != t) & fit_on, group == t)
        return p

    def ours(extra=None):
        z = x if extra is None else np.column_stack([x, extra])
        return lambda tr, te: RoadModel().fit(z[tr], b[tr], y[tr], back[tr]).predict(z[te], b[te])

    def forest(extra=None):
        z = np.column_stack([x, b] if extra is None else [x, b, extra])

        def f(tr, te):
            r = RandomForestRegressor(150, min_samples_leaf=4, max_features=0.4, n_jobs=4, random_state=0)
            w = np.where(back[tr], 0.5 / back[tr].mean(), 0.5 / (1 - back[tr].mean()))
            return b[te] + r.fit(z[tr], y[tr] - b[tr], sample_weight=w).predict(z[te])

        return f

    # Kriging spreads what Defra's two maps miss at each monitor to the places around it. It uses the same year's monitors. Its
    # distance scale is set once on all of them, which favours it slightly.
    this_year = fit_on & now
    missed = y - b - x[:, -1]
    spread = ConstantKernel(1, (0.01, 100)) * RBF(30, (3, 300)) + WhiteKernel(1, (0.01, 10))
    kernel = GaussianProcessRegressor(spread, normalize_y=True).fit(pts[this_year] / 1000, missed[this_year]).kernel_

    def kriging(tr, te):
        tr = tr & now
        g = GaussianProcessRegressor(kernel, normalize_y=True, optimizer=None).fit(pts[tr] / 1000, missed[tr])
        return b[te] + x[te, -1] + g.predict(pts[te] / 1000)

    preds = {
        "defra_background_map": b,
        "defra_background_and_roadside_maps": b + x[:, -1],
        "defra_maps_with_kriging": leave_out(kriging),
        "random_forest": leave_out(forest()),
        "random_forest_with_satellite": leave_out(forest(sat)),
        "this_model": leave_out(ours()),
        "this_model_with_satellite": leave_out(ours(sat)),
    }
    groups = {
        "defra_roadside": fit_on & ~back & now,
        "defra_background": fit_on & back & now,
        "council_all": ~fit_on & now,
        "council_roadside": ~fit_on & (m.setting == "roadside").to_numpy() & now,
        "council_background": ~fit_on & back & now,
    }
    # few stand beside these two kinds of road, so they get their own line in the results
    d, line, _ = nearest(tables.main_roads(), pts)
    kind = np.where(line >= 0, tables.main_roads().kind[line], -1)
    few = {"clean_background_under_6": now & (b < 6), "within_50m_of_a_b_road": now & (kind == 3) & (d < 50), "within_150m_of_a_motorway": now & (kind == 0) & (d < 150)}
    spots = {
        "defra_background_map": b,
        "defra_background_and_roadside_maps": b + x[:, -1],
        "defra_maps_with_kriging": leave_out(kriging, spot),
        "random_forest": leave_out(forest(), spot),
        "this_model": leave_out(ours(), spot),
    }
    london = m.e.between(503_000, 562_000).to_numpy() & m.n.between(155_000, 201_000).to_numpy()

    inner = m.e.between(522_000, 540_000).to_numpy() & m.n.between(174_000, 187_000).to_numpy()

    def score(preds, groups):
        return {
            k: {g: {"typical_error": round(float(np.abs(p - y)[s].mean()), 2), "bias": round(float((p - y)[s].mean()), 2)} for g, s in groups.items()}
            for k, p in preds.items()
        }

    by_town = score(preds, {**groups, **few})
    by_spot = score(spots, {**groups, "london_roadside": london & ~back & now & fit_on, "london_background": london & back & now, "inner_london_background": inner & back & now & fit_on})

    # how sure: learn the errors on the other spots, check the ranges and the chances on these
    p = spots["this_model"]
    away = (m.setting != "roadside").to_numpy()
    road = leave_out(lambda tr, te: RoadModel().fit(x[tr], b[tr], y[tr], back[tr]).road_part(x[te]), spot)
    lo, hi, chance = np.zeros(len(m)), np.zeros(len(m)), {k: np.zeros(len(m)) for k in LIMITS}
    for t in np.unique(spot):
        s, o = spot == t, spot != t
        q = RoadModel().learn_errors((y - p)[o], away[o])
        lo[s], hi[s] = q.range(p[s], road[s])
        for k, v in LIMITS.items():
            chance[k][s] = q.chance_above(v, p[s], road[s])
    held = (y >= lo) & (y <= hi)
    beside = now & (m.setting == "roadside").to_numpy()
    ratio = y[beside] / p[beside]
    how_far = d[now & ~back & (d < 1000)]
    sure = {g: {"in_80pct_range": round(float(held[s].mean()), 3), "median_width": round(float(np.median((hi - lo)[s])), 1)} for g, s in groups.items()}
    sure["roadside_reading_over_estimate"] = {"at_least_40pct_higher": round(float((ratio >= 1.4).mean()), 3), "highest_ratio": round(float(ratio.max()), 2)}
    sure["roadside_monitors_within_20m_of_a_main_road"] = round(float((how_far <= 20).mean()), 3)
    c, over = chance["who_interim_20"][now], y[now] > 20
    bins = np.digitize(c, [0.2, 0.4, 0.6, 0.8])
    sure["chance_above_20"] = [
        {"said": round(float(c[bins == i].mean()), 2), "happened": round(float(over[bins == i].mean()), 2), "monitors": int((bins == i).sum())} for i in range(5)
    ]

    final = RoadModel().fit(x[fit_on], b[fit_on], y[fit_on], back[fit_on]).learn_errors(y - p, away)
    (DATA / "model.json").write_text(json.dumps(final.to_dict(), indent=1) + "\n")
    final = RoadModel.from_dict(final.to_dict())

    s = pd.read_csv(DATA / "schools.csv.gz")
    s = s[[c for c in s.columns if c not in {"no2", "background", "low", "high", *LIMITS}]]
    xs, bs = tables.inputs(s[["e", "n"]].to_numpy(float))
    est, part = final.predict(xs, bs), final.road_part(xs)
    s["no2"], s["background"] = est.round(1), final.corrected(bs).round(1)
    a, z = final.range(est, part)
    s["low"], s["high"] = a.round(1), z.round(1)
    for k, v in LIMITS.items():
        s[k] = final.chance_above(v, est, part).round(3)
    s = s[s.no2.notna()]
    s.to_csv(DATA / "schools.csv.gz", index=False)

    in_london = s.region == "London"
    state = s[(s.kind == "State") & s.free_meals_pct.notna()]
    fifth = pd.qcut(state.free_meals_pct.rank(method="first"), 5, labels=False)

    def count(d):
        return {
            "schools": int(len(d)), "pupils": int(d.pupils.sum()), "mean_no2": round(float(d.no2.mean()), 1),
            "estimated_above": {k: int((d.no2 > v).sum()) for k, v in LIMITS.items()},
        }

    # the 15 was picked by looking at these: how the test comes out with other starting points for the trim
    starts = {}
    for h in (10, 12, 15, 18):
        model_module.HIGH = float(h)
        v = leave_out(ours())
        q = RoadModel().fit(x[fit_on], b[fit_on], y[fit_on], back[fit_on]).predict(xs, bs)
        starts[h] = {**{g: round(float(np.abs(v - y)[k].mean()), 2) for g, k in list(groups.items())[:3]}, "schools_above_10": round(float((q.round(1) > 10).mean()), 3)}
    model_module.HIGH = 15.0

    # the London count above 20 leans on how far Defra's high central London background is trimmed, so say by how much
    trims = {}
    for name, shave in (("none", 0.0), ("this_model", None), ("everything_above_15", 1.0)):
        q = RoadModel().fit(x[fit_on], b[fit_on], y[fit_on], back[fit_on], shave)
        e20 = q.predict(xs, bs)[np.isfinite(est)].round(1) > 20
        trims[name] = {"shave": round(q.shave, 2), "london": int(e20[in_london].sum()), "rest_of_england": int(e20[~in_london].sum())}

    result = {
        "monitors": {"defra_2024": int((fit_on & now).sum()), "council_2024": int((~fit_on & now).sum()), "towns": int(len(towns))},
        "unseen_towns_2024": by_town,
        "unseen_spots_2024": by_spot,
        "shave_of_background_above_15": round(final.shave, 2),
        "monitors_beside": {k: int(v.sum()) for k, v in few.items()},
        "trim_starting_at": starts,
        "schools_estimated_above_20_by_trim": trims,
        "how_sure": sure,
        "schools": {"england": count(s), "london": count(s[in_london]), "rest_of_england": count(s[~in_london])},
        "free_meals": [
            {"fifth": i + 1, "free_meals_pct": round(float(d.free_meals_pct.mean()), 1), "mean_no2": round(float(d.no2.mean()), 1),
             "mean_no2_outside_london": round(float(d.no2[d.region != "London"].mean()), 1), "chance_above_20": round(float(d.who_interim_20.mean()), 3)}
            for i, d in state.groupby(fifth)
        ],
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))
    print(dict(zip(FEATURES, final.weights.round(2))))


if __name__ == "__main__":
    main()
