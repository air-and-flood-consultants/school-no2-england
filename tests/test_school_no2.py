import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import trapezoid

from school_no2 import cli, tables, tool
from school_no2.model import BESIDE, FAR, FEATURES, HIGH, RoadModel, modelled_road
from school_no2.roads import KINDS, REACH, SCALES, Roads, nearest, road_weight

ROOT = Path(__file__).resolve().parents[1]


# --- roads


def straight():
    """One A road (kind 2) due north, 4 km long, and a B road 300 m to its east."""
    return Roads([[0, -2000], [0, 0], [0, 2000], [300, -2000], [300, 2000]], [0, 3], kind=[2, 3], value=[30, 0])


def test_road_weight_matches_the_integral_beside_a_long_straight_road():
    d, s = 30.0, 40.0
    y = np.linspace(-REACH, REACH, 200_001)
    r = np.hypot(d, y)
    want = trapezoid(np.where(r <= REACH, np.exp(-r / s) / s, 0), y)
    got = road_weight(straight(), [[-d, 0]]).reshape(len(KINDS), len(SCALES))
    assert got[2, SCALES.index(40)] == pytest.approx(want, rel=0.01)
    assert got[0].sum() == 0 and got[1].sum() == 0  # no motorway and no dual carriageway here


def test_road_weight_fades_and_reaches_zero():
    w = [road_weight(straight(), [[-d, 0]]).sum() for d in (5, 20, 60, 200, 600)]
    assert all(a > b for a, b in zip(w, w[1:])) and w[-1] == 0


def test_many_points_give_the_same_answer_as_one_at_a_time():
    rng = np.random.default_rng(0)
    p = rng.uniform(-900, 900, (40, 2)) + rng.integers(0, 2, (40, 1)) * 4000
    roads = Roads(np.array([[0, -9000], [40, 9000], [-700, 4000], [5000, 4200]], dtype=float), [0, 2], kind=[2, 0])
    assert np.allclose(road_weight(roads, p), np.vstack([road_weight(roads, [q]) for q in p]))


def test_nearest_finds_the_line_and_the_closest_spot():
    d, line, spot = nearest(straight(), [[-40, 10], [290, 5], [9000, 0]])
    assert d[:2].tolist() == [40, 10] and line.tolist() == [0, 1, -1] and np.isinf(d[2])
    assert spot[0].tolist() == [0, 10]


def test_roads_survive_saving(tmp_path):
    a = straight()
    a.save(tmp_path / "r.npz")
    b = Roads.load(tmp_path / "r.npz")
    p = [[-20, 0], [280, 900]]
    assert np.allclose(road_weight(a, p), road_weight(b, p)) and b.value.tolist() == [30, 0]


# --- model


def made_up(n=600):
    rng = np.random.default_rng(1)
    x = rng.exponential(1, (n, len(FEATURES))) * (rng.random((n, len(FEATURES))) < 0.4)
    b = rng.uniform(4, 30, n)
    true = np.zeros(len(FEATURES))
    true[[0, 2, 3]] = [4, 3, 0.6]
    y = b - 0.4 * np.maximum(b - HIGH, 0) + x @ true + rng.normal(0, 1, n)
    return x, b, y, rng.random(n) < 0.3, true


def test_the_fit_recovers_known_weights_and_none_is_negative():
    x, b, y, back, true = made_up()
    m = RoadModel().fit(x, b, y, back)
    assert RoadModel().fit(x, b, y, back, shave=0).shave == 0
    assert (m.weights >= 0).all() and m.shave == pytest.approx(0.4, abs=0.06)
    assert np.allclose(m.weights, true, atol=0.25)


def test_far_from_roads_the_answer_is_the_background():
    m = tables.model()
    assert m.predict(np.zeros((1, len(FEATURES))), [8.0])[0] == 8.0


def test_ranges_and_chances():
    e = np.linspace(-10, 10, 2001)
    m = RoadModel(np.zeros(len(FEATURES))).learn_errors(np.r_[e / 5, e], np.r_[np.ones(2001, bool), np.zeros(2001, bool)])
    widths = np.subtract(*m.range([20] * 4, [0, FAR, (FAR + BESIDE) / 2, BESIDE])[::-1])
    assert np.allclose(widths, [3.2, 3.2, 9.6, 16], atol=0.1)  # no jump
    lo, hi = m.range([20, 20], [0, BESIDE])
    assert np.allclose([lo[0], hi[0], lo[1], hi[1]], [18.4, 21.6, 12, 28], atol=0.05)
    assert m.chance_above(20, [20], [5])[0] == pytest.approx(0.5, abs=0.01)
    assert m.chance_above(40, [20], [0])[0] == 0
    assert (m.range([0.5], [0])[0] >= 0).all()


def test_the_modelled_road_never_takes_away():
    assert modelled_road(20, 10, 5) == 0
    assert modelled_road(10, 20, 0) == 10
    assert modelled_road(10, 0, np.inf) == 0


# --- the published tables


def test_school_table_is_whole():
    s = tables.schools()
    assert s.urn.is_unique and len(s) > 24_000 and s.council.nunique() >= 151
    assert ((s.low <= s.no2) & (s.no2 <= s.high)).all()
    assert (s.who_guideline_10 >= s.who_interim_20).all() and (s.who_interim_20 >= s.legal_40).all()
    assert not {"head", "title", "firstname", "lastname"} & {c.lower() for c in s.columns}


def test_stored_estimates_match_a_fresh_calculation():
    s = tables.schools().sample(200, random_state=0)
    x, b = tables.inputs(s[["e", "n"]].to_numpy(float))
    assert np.allclose(tables.model().predict(x, b), s.no2, atol=0.051)


def test_only_defra_monitors_are_published():
    m = pd.read_csv(ROOT / "data/monitors.csv")
    assert set(m.network) == {"Defra"} and len(m[m.year == 2024]) == 372
    assert "not_published/" in (ROOT / ".gitignore").read_text()


def test_the_model_beats_defras_map_at_the_published_monitors():
    m = pd.read_csv(ROOT / "data/monitors.csv").query("year == 2024")
    x, b = tables.inputs(m[["e", "n"]].to_numpy(float))
    miss = np.abs(tables.model().predict(x, b) - m.no2)
    beside = m.setting == "roadside"
    assert np.abs(b - m.no2)[beside].mean() == pytest.approx(11.11, abs=0.02)  # recomputed, not read from metrics.json
    assert miss[beside].mean() < 5 and miss[~beside].mean() < 1.9


def test_the_range_holds_at_defras_monitors():
    k = json.loads((ROOT / "results/metrics.json").read_text())["how_sure"]
    assert 0.78 <= k["defra_roadside"]["in_80pct_range"] <= 0.92
    assert 0.78 <= k["defra_background"]["in_80pct_range"] <= 0.95


# --- the tool


def test_find_a_school_by_postcode_name_or_number():
    a = tool.school("se1 6hr")
    assert a["council"] == "Southwark" and a["school"].startswith("St George's Cathedral")
    assert tool.school(str(a["urn"]))["school"] == a["school"]
    assert tool.school("St Mary")["matches"] > 100
    assert a["no2"] == pytest.approx(a["from_background"] + a["from_main_roads_nearby"], abs=0.11)


def test_a_council_is_sorted_and_counts_agree():
    r = tool.council("leeds", 20)
    v = [s["no2"] for s in r["highest"]]
    assert v == sorted(v, reverse=True) and len(v) == 20
    n = r["estimated_above"]
    assert n["who_guideline_10"] >= n["who_interim_20"] >= n["legal_40"]


def test_further_from_the_road_is_cleaner_and_both_kinds_of_coordinates_agree():
    a = tool.place(531700, 179270)
    v = list(a["no2_by_metres_from_that_road"].values())
    assert v[0] > v[3] and v[0] > v[-1]
    b = tool.place(51.4971, -0.1040)
    assert abs(b["easting"] - 531700) < 60 and abs(b["northing"] - 179270) < 60


def test_a_motorway_and_a_b_road_both_count():
    m1 = tool.place(52.3064, -1.1217)
    v = m1["no2_by_metres_from_that_road"]
    assert m1["nearest_main_road"]["kind"] == "motorway" and v[5] - m1["from_background"] > 5 and v[50] - m1["from_background"] > 2
    dale = tool.place(54.1466, -2.0453)["no2_by_metres_from_that_road"]
    assert max(dale.values()) < 6  # a quiet country B road
    percy = tool.place(424776, 564865)
    assert percy["nearest_main_road"]["kind"] == "B road" and percy["from_main_roads_nearby"] > 3


@pytest.mark.parametrize("spot", [(51.48, -3.18), (55.95, -3.19), (325000, 674000), (float("nan"), 1), (100, 100)])
def test_places_outside_england_are_refused(spot):
    with pytest.raises(tool.NotFound, match="not in England"):
        tool.place(*spot)


@pytest.mark.parametrize("query", ["", "  ", "a"])
def test_a_blank_question_is_not_answered(query):
    with pytest.raises(tool.NotFound):
        tool.school(query)


def test_a_curly_apostrophe_and_json_after_the_command_work(capsys):
    assert cli.main(["school", "St George\u2019s Cathedral", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["council"] == "Southwark"


def test_bad_input_is_refused_in_words(capsys):
    assert cli.main(["council", "Leeds", "--top", "-5"]) == 2
    capsys.readouterr()
    assert cli.main(["school", "Hogwarts"]) == 2
    assert "no school in the table" in capsys.readouterr().err
    assert cli.main(["council", "Cardiff"]) == 2
    assert cli.main(["place", "100", "100"]) == 2


def test_command_line_prints_an_answer(capsys):
    assert cli.main(["school", "SE1 6HR"]) == 0
    out = capsys.readouterr().out
    assert "likely" in out and "not a measurement" in out
    assert cli.main(["--json", "council", "Leeds", "--top", "3"]) == 0
    assert len(json.loads(capsys.readouterr().out)["highest"]) == 3


def test_the_readme_quotes_the_measured_results():
    m = json.loads((ROOT / "results/metrics.json").read_text())
    text = (ROOT / "README.md").read_text()
    names = {
        "Defra's background map |": "defra_background_map",
        "Defra's background and roadside maps together": "defra_background_and_roadside_maps",
        "Both Defra maps, adjusted": "defra_maps_with_kriging",
        "Random Forest |": "random_forest",
        "**This model**": "this_model",
    }
    for label, key in names.items():
        line = next(v for v in text.splitlines() if v.startswith("| " + label))
        t = m["unseen_towns_2024"][key]
        for g in ("defra_roadside", "defra_background"):
            assert f"{t[g]['typical_error']:.1f}" in line, (label, g)
    flat = " ".join(text.split())
    s, f = m["schools"], m["free_meals"]
    e, ldn = s["england"]["estimated_above"], s["london"]["estimated_above"]
    assert f"We estimate {e['who_guideline_10'] / s['england']['schools']:.0%} of schools are above" in flat and f"{s['england']['schools']:,}" in text
    assert f"We estimate {e['who_interim_20']} schools are above 20, and {ldn['who_interim_20']} of those are in London" in flat
    assert ldn["who_guideline_10"] > 0.99 * s["london"]["schools"] and e["legal_40"] == 0
    trim = m["schools_estimated_above_20_by_trim"]
    assert trim["this_model"]["london"] == ldn["who_interim_20"] and f"Untrimmed, {trim['none']['london']:,} London schools" in flat
    assert f"average of {f[4]['mean_no2']} for the fifth" in flat and f"and {f[0]['mean_no2']} for the fifth with the fewest" in flat
    assert f"{f[4]['mean_no2_outside_london']} against {f[0]['mean_no2_outside_london']}" in text
    n = m["monitors_beside"]
    assert f"Only {n['within_50m_of_a_b_road']} monitors are within 50 metres of a B road and {n['within_150m_of_a_motorway']} within 150" in flat
    a, b = m["unseen_towns_2024"]["this_model"], m["unseen_towns_2024"]["this_model_with_satellite"]
    assert b["defra_background"]["typical_error"] > a["defra_background"]["typical_error"] and b["council_all"]["typical_error"] < a["council_all"]["typical_error"]
    k = m["how_sure"]
    assert 1 / 9 < k["roadside_reading_over_estimate"]["at_least_40pct_higher"] < 1 / 7 and 1.9 < k["roadside_reading_over_estimate"]["highest_ratio"] < 2.2
    assert k["roadside_monitors_within_20m_of_a_main_road"] > 0.9
    assert f"held {k['defra_roadside']['in_80pct_range']:.0%} to {k['defra_background']['in_80pct_range']:.0%}" in text
    assert f"{k['council_all']['in_80pct_range']:.0%} at council-run" in text


# --- traffic counts


def traffic_results():
    return json.loads((ROOT / "results/traffic.json").read_text())


def test_multiplying_a_road_by_its_traffic():
    p = [[-20, 0], [290, 0]]
    plain, twice = road_weight(straight(), p), road_weight(straight(), p, times=[2, 1])
    a = 2 * len(SCALES)  # the A road's columns, then the B road's
    assert np.allclose(twice[:, a : a + 3], 2 * plain[:, a : a + 3]) and np.allclose(twice[:, a + 3 :], plain[:, a + 3 :])


def test_the_traffic_tables_fit_the_road_map():
    c, p = tables.road_counts(), tables.traffic_points()
    n = len(tables.main_roads().first)
    assert len(c["point"]) == len(c["borrowed"]) == len(c["share"]) == n
    assert c["point"].min() == -1 and c["point"].max() == len(p) - 1 and not c["borrowed"][c["point"] < 0].any()
    assert set(np.unique(c["share"])) == {0.5, 1.0}
    assert p.point.is_unique and (p.vehicles_2024 > 0).all() and p.vehicles_2024.max() < 250_000
    assert set(p.method_2024) == {"counted", "estimated"} and not [k for k in p.columns if "2025" in k]


def test_each_kind_of_count_is_labelled():
    s = tables.schools().sample(400, random_state=1)
    seen = {}
    for r in tool.roads_beside(s[["e", "n"]].to_numpy(float)):
        if r is None:
            continue
        t = r["traffic"]
        seen[t["how"]] = t
        assert t["meaning"].startswith(tool.COUNTS[t["how"]]) and ("vehicles_a_day" in t) == (t["how"] != "none")
        assert r["metres"] <= 1000
    assert set(seen) == set(tool.COUNTS)


def test_a_motorway_count_is_large_and_percy_street_has_none():
    m1 = tool.place(52.3064, -1.1217)["nearest_main_road"]["traffic"]
    assert m1["road"] == "M1" and m1["vehicles_a_day"] > 60_000 and m1["vehicles_a_day"] % 100 == 0
    assert tool.place(424776, 564865)["nearest_main_road"]["traffic"] == {"how": "none", "meaning": tool.COUNTS["none"]}


def test_far_from_any_main_road_there_is_no_count():
    assert tool.roads_beside([[400_000, 30_000]]) == [None]  # at sea


def test_the_count_is_shown_as_information(capsys):
    assert cli.main(["school", "SE1 6HR"]) == 0
    out = capsys.readouterr().out
    assert "vehicles a day" in out and "Not part of the estimate" in out
    assert cli.main(["council", "Leeds", "--top", "3"]) == 0
    assert "b borrowed from elsewhere on that road" in capsys.readouterr().out
    assert all("traffic" in s["nearest_main_road"] for s in tool.council("Leeds", 3)["highest"] if s["nearest_main_road"])


def test_the_traffic_test_failed_its_rule_and_the_model_did_not_change():
    t, m = traffic_results(), json.loads((ROOT / "results/metrics.json").read_text())
    r, b = (t["unseen_towns_2024"][g]["with_traffic_added"] for g in ("defra_roadside", "defra_background"))
    assert t["passed"] is (r["range_95pct"][1] < 0 and b["change"] < 0.05) is False
    for g, s in t["unseen_towns_2024"].items():
        assert s["this_model"] == m["unseen_towns_2024"]["this_model"][g]
    assert len(tables.model().weights) == len(FEATURES) == 4


def signed(v):
    v = round(v + 0.0, 2)
    return "0.00" if v == 0 else f"{v:+.2f}"


def test_the_words_quote_the_traffic_results():
    t = traffic_results()
    road, back = t["unseen_towns_2024"]["defra_roadside"], t["unseen_towns_2024"]["defra_background"]
    readme, method = (" ".join((ROOT / f).read_text().split()) for f in ("README.md", "docs/METHOD.md"))
    a, b = road["with_traffic_added"], road["this_model"]
    assert f"was {a['typical_error']:.2f} with counts and {b['typical_error']:.2f} without" in readme
    assert "between {} and {} (95% range)".format(*map(signed, a["range_95pct"])) in readme
    assert f"{back['with_traffic_added']['typical_error']:.2f} against {back['this_model']['typical_error']:.2f}" in readme
    n = t["schools_by_kind_of_count"]
    for k in tool.COUNTS:
        assert any(v.startswith(f"| {k} |") and v.endswith(f"| {n[k]:,} |") for v in (ROOT / "README.md").read_text().splitlines()), k
    assert f"The other {n['no main road within 1 km']:,} schools" in readme and sum(n.values()) == len(tables.schools())
    names = {
        "With traffic added": "with_traffic_added", "Traffic instead of road length": "traffic_instead_of_length",
        "Square root of traffic instead of road length": "root_of_traffic_instead_of_length",
        "Best of these four, chosen inside the training towns": "chosen_inside_training_towns",
    }
    for label, k in names.items():
        cells = [f"{g[k]['typical_error']:.2f} | {signed(g[k]['change'])} ({signed(g[k]['range_95pct'][0])} to {signed(g[k]['range_95pct'][1])})" for g in (road, back)]
        assert f"| {label} | {cells[0]} | {cells[1]} |" in method, (label, cells)
    c = t["unseen_towns_2024"]["council_all"]
    assert f"All 77: {c['this_model']['typical_error']:.2f} without and {c['with_traffic_added']['typical_error']:.2f} with (change {signed(c['with_traffic_added']['range_95pct'][0])} to {signed(c['with_traffic_added']['range_95pct'][1])})" in method
    q = c["root_of_traffic_instead_of_length"]
    assert f"{q['typical_error']:.2f}, but its range runs from {signed(q['range_95pct'][0])} to {signed(q['range_95pct'][1])}" in method
    f = road["random_forest_with_traffic"]
    assert f"from {road['random_forest']['typical_error']:.2f} to {f['typical_error']:.2f} (change {signed(f['range_95pct'][0])} to {signed(f['range_95pct'][1])})" in method
    assert f"is {t['error_left_against_traffic_rank_correlation']:.2f}. One likely" in method
    k = t["typical_error_by_kind_of_count"]["measured"]
    assert f"At the {k['monitors']} roadside monitors beside a road counted in 2024, the error is {k['this_model']:.2f} without and {k['with_traffic_added']:.2f} with" in method
    others = [v["defra_roadside"] for v in t["change_with_other_settings"].values()]
    assert f"between {signed(min(others))} and {signed(max(others))} each time" in method and min(others) > -0.005
    assert "the three added measures get no weight at all" in method and t["weights_with_traffic_added"][4:] == [0, 0, 0]
    c5 = c["random_forest_with_traffic"]
    assert f"from {c['random_forest']['typical_error']:.2f} to {c5['typical_error']:.2f} (change {signed(c5['range_95pct'][0])} to {signed(c5['range_95pct'][1])})" in method
    p = t["percy_street_newcastle"][0]
    assert p["count"] == "none" and f"measured {p['measured']:.0f} and stays at {p['with_traffic_added']:.0f}" in method


def test_the_mcp_server_offers_the_three_questions():
    pytest.importorskip("mcp")
    import asyncio

    from school_no2.mcp_server import server

    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"school_no2", "council_schools_no2", "place_no2"}


def test_the_mcp_server_says_why_it_cannot_answer():
    pytest.importorskip("mcp")
    from mcp.server.mcpserver.exceptions import ToolError

    from school_no2 import mcp_server

    with pytest.raises(ToolError, match="Kingston upon Hull"):
        mcp_server.council_schools_no2("Hull")
