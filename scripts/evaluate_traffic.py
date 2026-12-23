"""Does knowing how busy each road is make the estimate better? The same test as evaluate.py, with and without traffic counts.

    python scripts/evaluate_traffic.py

Each town in turn is left out, the model is fitted to Defra's monitors in the other towns, and the town is predicted. The change in the
typical error gets a range from drawing whole towns again and again, because monitors in one town are alike.

The rule was fixed before the first run: the traffic model replaces the present one only if the range of the change beside roads is all
below zero and the error away from roads does not rise by 0.05 or more. Writes results/traffic.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from school_no2 import tables, tool  # noqa: E402
from school_no2.model import RoadModel  # noqa: E402
from school_no2.roads import KINDS, SCALES, nearest, road_weight  # noqa: E402

TOWN = 12_000
UNIT = 20_000  # vehicles a day
DRAWS = 10_000
HOW = ("measured", "estimated", "borrowed", "none")


def line_traffic(year, borrow=True, by_distance=False):
    """Vehicles a day on each line, and where the figure comes from. A line without a figure for that year gets the middle value for its kind."""
    p, c, kind = tables.traffic_points(), tables.road_counts(), tables.main_roads().kind
    if by_distance:  # the plainer match: the nearest count point on the road number, whatever lies between
        z = np.load(ROOT / "not_published/straight_line_match.npz")
        v, has = z[f"v{year}"], z["has"]
    else:
        v, has = p[f"vehicles_{year}"].to_numpy(float)[c["point"]], (c["point"] >= 0) & (borrow | ~c["borrowed"])
    has = has & np.isfinite(v)
    v = np.where(has, v, np.nan)
    for k in range(len(KINDS)):
        v[(kind == k) & ~has] = np.median(v[(kind == k) & has])
    counted = (p[f"method_{year}"] == "counted").to_numpy()[c["point"]]
    how = np.select([~has, c["borrowed"], counted], [3, 2, 0], 1)
    return v, how, c["share"]


def traffic_measures(points, year, power, halve=True, scale_clean=True, **match):
    """The model's three road measures with each metre multiplied by (vehicles a day / 20,000) to the given power."""
    v, _, share = line_traffic(year, **match)
    w = road_weight(tables.main_roads(), points, (v * (share if halve else 1) / UNIT) ** power).reshape(len(points), len(KINDS), len(SCALES))
    if scale_clean:
        ordinary = [KINDS.index("a_single"), KINDS.index("b_road")]
        w[:, ordinary] *= np.clip(tables.background(points, year) / tables.QUIET, 0, 1)[:, None, None]
    return w.sum(axis=1)


def main():
    began = time.time()
    m = pd.concat([pd.read_csv(ROOT / "data/monitors.csv"), pd.read_csv(ROOT / "not_published/council_monitors.csv")], ignore_index=True)
    pts, y = m[["e", "n"]].to_numpy(float), m.no2.to_numpy()
    x, b = np.zeros((len(m), 4)), np.zeros(len(m))
    full, root = np.zeros((len(m), 3)), np.zeros((len(m), 3))
    beside_v, beside_how = np.zeros(len(m)), np.zeros(len(m), int)
    far, line, _ = nearest(tables.main_roads(), pts)
    for year in (2023, 2024):
        s = (m.year == year).to_numpy()
        x[s], b[s] = tables.inputs(pts[s], year)
        full[s], root[s] = traffic_measures(pts[s], year, 1), traffic_measures(pts[s], year, 0.5)
        v, how, _ = line_traffic(year)
        beside_how[s] = np.where(line[s] >= 0, how[line[s]], 3)
        beside_v[s] = np.where(beside_how[s] < 3, v[line[s]], np.nan)  # the middle value stands in for a count in the test, but it is not one
    fit_on, now = (m.network == "Defra").to_numpy(), (m.year == 2024).to_numpy()
    back, road = (m.setting == "background").to_numpy(), (m.setting == "roadside").to_numpy()
    town = fcluster(linkage(pts, "single"), TOWN, "distance")
    towns = np.unique(town)

    options = {
        "this_model": x,
        "with_traffic_added": np.column_stack([x, full]),
        "traffic_instead_of_length": np.column_stack([full, x[:, 3]]),
        "root_of_traffic_instead_of_length": np.column_stack([root, x[:, 3]]),
    }

    def predict(z, tr, te):
        return RoadModel().fit(z[tr], b[tr], y[tr], back[tr]).predict(z[te], b[te])

    def leave_out(f):
        p = np.zeros(len(m))
        for t in towns:
            p[town == t] = f((town != t) & fit_on, town == t)
        return p

    preds = {k: leave_out(lambda tr, te, z=z: predict(z, tr, te)) for k, z in options.items()}

    # the honest choice: which option does best is decided inside the training towns, in ten groups of towns, never on the town tested
    group = np.random.default_rng(0).permutation(town.max() + 1)[town] % 10

    def choose(tr, te, chosen):
        cost = {}
        for k, z in options.items():
            p = np.full(len(m), np.nan)
            for g in range(10):
                i, o = tr & (group != g), tr & (group == g)
                if o.any():
                    p[o] = predict(z, i, o)
            e = np.abs(p - y)
            cost[k] = e[tr & now & ~back].mean() + e[tr & now & back].mean()
        best = min(cost, key=cost.get)
        chosen[best] = chosen.get(best, 0) + 1
        return predict(options[best], tr, te)

    def honest():
        chosen = {}
        return leave_out(lambda tr, te: choose(tr, te, chosen)), chosen

    def forest(z, seed):
        def f(tr, te):
            w = np.where(back[tr], 0.5 / back[tr].mean(), 0.5 / (1 - back[tr].mean()))
            r = RandomForestRegressor(60, min_samples_leaf=4, max_features=0.4, n_jobs=1, random_state=seed)
            return b[te] + r.fit(z[tr], y[tr] - b[tr], sample_weight=w).predict(z[te])
        return leave_out(f), None

    # these do not depend on each other, so they run two at a time
    plain, extra = np.column_stack([x, b]), np.column_stack([x, b, full, root])
    jobs = [delayed(honest)()] + [delayed(forest)(z, s) for z in (plain, extra) for s in (0, 1)]
    (preds["chosen_inside_training_towns"], chosen), *f = Parallel(n_jobs=2)(jobs)
    preds["random_forest"] = (f[0][0] + f[1][0]) / 2
    preds["random_forest_with_traffic"] = (f[2][0] + f[3][0]) / 2
    print(f"{time.time() - began:.0f} s: every method tested", flush=True)

    groups = {
        "defra_roadside": fit_on & ~back & now, "defra_background": fit_on & back & now, "council_all": ~fit_on & now,
        "council_roadside": ~fit_on & road & now, "council_background": ~fit_on & back & now,
    }
    draw = np.random.default_rng(1).integers(0, len(towns), (DRAWS, len(towns)))

    def change(new, old, s):
        gain = np.abs(new - y) - np.abs(old - y)
        total, n = (np.bincount(np.searchsorted(towns, town[s]), v, len(towns)) for v in (gain[s], np.ones(s.sum())))
        with np.errstate(invalid="ignore"):
            q = total[draw].sum(axis=1) / n[draw].sum(axis=1)
        lo, hi = np.nanquantile(q, [0.025, 0.975])
        change, lo, hi = (round(float(v), 3) + 0.0 for v in (gain[s].mean(), lo, hi))  # + 0.0 turns -0.0 into 0.0
        return {"change": change, "range_95pct": [lo, hi]}

    def score(s):
        out = {k: {"typical_error": round(float(np.abs(p - y)[s].mean()), 2), "bias": round(float((p - y)[s].mean()), 2)} for k, p in preds.items()}
        for k in options.keys() - {"this_model"} | {"chosen_inside_training_towns"}:
            out[k].update(change(preds[k], preds["this_model"], s))
        out["random_forest_with_traffic"].update(change(preds["random_forest_with_traffic"], preds["random_forest"], s))
        return out

    by_group = {g: score(s) for g, s in groups.items()}
    main_test = by_group["defra_roadside"]["with_traffic_added"], by_group["defra_background"]["with_traffic_added"]
    passed = main_test[0]["range_95pct"][1] < 0 and main_test[1]["change"] < 0.05

    old = json.loads((ROOT / "results/metrics.json").read_text())["unseen_towns_2024"]["this_model"]
    for g in groups:
        assert by_group[g]["this_model"] == old[g], (g, by_group[g]["this_model"], old[g])
    print("the present model scores exactly as in results/metrics.json", flush=True)

    # does the answer hang on how the counts were matched, or on what counts as one town?
    def rerun(measure, group):
        ids = np.unique(group)
        z, p, q = np.column_stack([x, measure]), np.zeros(len(m)), np.zeros(len(m))
        for t in ids:
            tr, te = (group != t) & fit_on, group == t
            p[te], q[te] = predict(z, tr, te), predict(x, tr, te)
        return {g: round(float((np.abs(p - y) - np.abs(q - y))[groups[g]].mean()), 3) for g in ("defra_roadside", "defra_background")}

    def measures(**how):
        out = np.zeros((len(m), 3))
        for year in (2023, 2024):
            s = (m.year == year).to_numpy()
            out[s] = traffic_measures(pts[s], year, 1, **how)
        return out

    other_ways = {
        "both directions on each carriageway": rerun(measures(halve=False), town),
        "no scaling in clean places": rerun(measures(scale_clean=False), town),
        "no borrowed counts": rerun(measures(borrow=False), town),
        "counts matched by distance alone": rerun(measures(by_distance=True), town),
        "towns 6 km apart": rerun(full, fcluster(linkage(pts, "single"), 6_000, "distance")),
        "towns 20 km apart": rerun(full, fcluster(linkage(pts, "single"), 20_000, "distance")),
    }
    print(f"{time.time() - began:.0f} s: other settings tested", flush=True)

    r = groups["defra_roadside"]
    left = (y - preds["this_model"])[r]
    known = np.isfinite(beside_v[r])
    rho = spearmanr(left[known], beside_v[r][known]).statistic
    third = pd.qcut(pd.Series(beside_v[r][known]), 3, labels=["quietest", "middle", "busiest"]).to_numpy()
    of = np.flatnonzero(r)[known]
    split = {}
    for name in ("quietest", "middle", "busiest"):
        i = of[third == name]
        split[name] = {
            "monitors": len(i), "vehicles_a_day": [int(beside_v[i].min()), int(beside_v[i].max())],
            **{k: round(float((preds[k] - y)[i].mean()), 2) for k in ("this_model", "with_traffic_added")},
        }
    by_label = {
        h: {"monitors": int((r & (beside_how == j)).sum()), **{k: round(float(np.abs(preds[k] - y)[r & (beside_how == j)].mean()), 2) for k in ("this_model", "with_traffic_added")}}
        for j, h in enumerate(HOW) if (r & (beside_how == j)).any()
    }
    w = m.assign(vehicles=beside_v, how=np.array(HOW)[beside_how], now=preds["this_model"], traffic=preds["with_traffic_added"])
    w["ratio"] = w.no2 / w.now
    w = w[now].rename(columns={"name": "name_"}).sort_values("ratio", ascending=False)

    def streets(d):
        return [
            {"name": k.name_, "area": k.area, "e": int(k.e), "n": int(k.n), "measured": k.no2, "this_model": round(k.now, 1), "with_traffic_added": round(k.traffic, 1), "vehicles_a_day": int(k.vehicles) if np.isfinite(k.vehicles) else None, "count": k.how}
            for k in d.itertuples()
        ]

    percy = w[np.hypot(w.e - 424776, w.n - 564865) < 50]  # the README already names this one; no other council reading is written out
    schools = tool.roads_beside(tables.schools()[["e", "n"]].to_numpy(float))
    of_schools = {h: sum(1 for v in schools if v and v["traffic"]["how"] == h) for h in HOW}
    of_schools["no main road within 1 km"] = sum(v is None for v in schools)
    final = RoadModel().fit(options["with_traffic_added"][fit_on], b[fit_on], y[fit_on], back[fit_on])
    result = {
        "rule": "replace the model only if the 95% range of the change at Defra's roadside monitors is all below zero and the error at its background monitors rises by less than 0.05",
        "passed": bool(passed),
        "towns": len(towns),
        "unseen_towns_2024": by_group,
        "options_chosen_inside_training_towns": chosen,
        "weights_with_traffic_added": [round(float(v), 3) for v in final.weights],
        "error_left_against_traffic_rank_correlation": round(float(rho), 2),
        "average_miss_by_traffic_on_nearest_main_road": split,
        "typical_error_by_kind_of_count": by_label,
        "change_with_other_settings": other_ways,
        "schools_by_kind_of_count": of_schools,
        "percy_street_newcastle": streets(percy),
        "most_underestimated_streets": streets(w[(w.network == "Defra") & (w.setting == "roadside")].head(12)),
    }
    (ROOT / "results/traffic.json").write_text(json.dumps(result, indent=2) + "\n")
    for g, s in by_group.items():
        print(g, {k: v["typical_error"] for k, v in s.items()}, s["with_traffic_added"]["range_95pct"])
    print("passed:", result["passed"], "| Percy Street:", result["percy_street_newcastle"])


if __name__ == "__main__":
    main()
