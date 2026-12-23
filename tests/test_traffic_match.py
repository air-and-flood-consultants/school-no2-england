"""Which traffic count goes with which road, and what the tool says about it."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from school_no2 import cli, tables, tool

ROOT = Path(__file__).resolve().parents[1]


def cut(roads):
    """Run the road cutter on (number, form, coordinates) rows. Returns the piece of each row and the roads met at its cuts."""
    for needed in ("shapely", "pyogrio", "rasterio", "requests"):
        pytest.importorskip(needed)
    import shapely

    sys.path.insert(0, str(ROOT / "scripts"))
    from build_traffic import pieces

    number, form = (np.array([r[k] for r in roads], dtype=object) for k in (0, 1))
    piece, met = pieces(np.array([shapely.LineString(r[2]) for r in roads]), number, np.array([n[0] != "B" for n in number]), form)
    return piece, [met.get(k, set()) for k in piece]


ONE, TWO, RING, SLIP = "Single Carriageway", "Dual Carriageway", "Roundabout", "Slip Road"
FAR_OFF = [("A9", TWO, [(90_000, 0), (90_000, 900)]), ("A9", TWO, [(90_020, 900), (90_020, 0)]), ("A8", SLIP, [(95_000, 0), (95_000, 50)])]


def test_a_road_is_cut_where_another_main_road_joins_but_not_at_a_b_road():
    piece, met = cut([
        ("A1", ONE, [(0, 0), (0, 1000)]), ("A1", ONE, [(0, 1000), (0, 2000)]), ("A1", ONE, [(0, 2000), (0, 3000)]),
        ("B5", ONE, [(0, 1000), (500, 1000)]), ("A2", ONE, [(0, 2000), (500, 2000)]), *FAR_OFF,
    ])
    assert piece[0] == piece[1] != piece[2]
    assert met[0] == met[2] == {"A2"} and met[4] == {"A1"}


def test_a_roundabout_cuts_the_road_all_the_way_round():
    # the A1 goes through on the west side, and the A2 joins on the east side
    west, east = [(0, 1000), (-20, 1020), (0, 1040)], [(0, 1000), (20, 1020)]
    ring = [("A1", RING, west), ("A1", RING, east), ("A1", RING, [(20, 1020), (0, 1040)])]
    roads = [("A1", ONE, [(0, 0), (0, 1000)]), ("A1", ONE, [(0, 1040), (0, 2000)]), *ring, *FAR_OFF]
    piece, _ = cut(roads)
    assert piece[0] == piece[1]
    piece, met = cut([*roads, ("A2", ONE, [(20, 1020), (900, 1020)])])
    assert piece[0] != piece[1] and met[0] == {"A2"}


def test_an_interchange_cuts_a_motorway_and_its_two_sides_stay_together():
    north = [("M1", TWO, [(0, y), (0, y + 3000)]) for y in (0, 3000)]
    south = [("M1", TWO, [(25, y + 3000), (25, y)]) for y in (0, 3000)]
    slips = [("M1", SLIP, [(0, 3000), (-300, 3200)]), ("M1", SLIP, [(25, 3000), (300, 3200)])]
    a = ("A2", ONE, [(-300, 3200), (-300, 9000)]), ("A2", ONE, [(300, 3200), (300, 9000)])
    piece, met = cut([*north, *south, *slips, *a, *FAR_OFF])
    assert piece[0] == piece[2] != piece[1] == piece[3] and met[0] == {"A2"}
    b = [("B7", *r[1:]) for r in a]  # only a B road at the end of the slip roads: the motorway goes on
    piece, _ = cut([*north, *south, *slips, *b, *FAR_OFF])
    assert len(set(piece[:4])) == 1


def test_a_school_near_a_junction_gets_the_count_from_its_own_side_of_it():
    # south of the A417 at Wantage the A338 is quiet. North of it, nearer in a straight line, it carries six times as much
    t = tool.school("Wantage Church of England Primary School")["nearest_main_road"]["traffic"]
    assert (t["road"], t["count_point"], t["vehicles_a_day"], t["how"]) == ("A338", 96174, 2400, "measured")


def test_no_figure_is_passed_off_as_another_years():
    p = tables.traffic_points()
    assert p.vehicles_2024.notna().all() and p.method_2024.notna().all()
    assert (p.vehicles_2023.isna() == p.method_2023.isna()).all() and p.vehicles_2023.isna().any()
    assert not p.point.isin([81128]).any()  # a retired point with nothing for 2024


def test_no_figure_does_not_mean_never_counted(capsys):
    r = tool.school("Greenholm School")
    traffic = r["nearest_main_road"]["traffic"]  # on the B2230, last counted in 2019
    assert traffic["how"] == "none" and "vehicles_a_day" not in traffic
    assert cli.main(["school", str(r["urn"])]) == 0
    out = capsys.readouterr().out
    assert "no 2024 figure on this road number within 10 km" in out and "may hold an older one" in out


def test_a_slip_road_says_the_figure_is_for_the_through_road(capsys):
    s = tables.schools()
    roads = tool.roads_beside(s[["e", "n"]].to_numpy(float))
    on_slip = [k for k, r in enumerate(roads) if r and r["slip_road"] and r["traffic"]["how"] != "none"]
    assert len(on_slip) == json.loads((ROOT / "results/traffic_match.json").read_text())["schools_nearest_a_slip_road_with_a_count"]
    assert all(roads[k]["traffic"]["how"] == "borrowed" and roads[k]["traffic"]["meaning"].endswith(tool.SLIP) for k in on_slip)
    assert cli.main(["school", str(s.urn.iloc[on_slip[0]])]) == 0
    out = capsys.readouterr().out
    assert "(slip road)" in out and "for the through road, not the slip road" in out


def test_a_street_without_a_count_shows_none_in_the_results():
    t = json.loads((ROOT / "results/traffic.json").read_text())
    streets = t["percy_street_newcastle"] + t["most_underestimated_streets"]
    assert any(v["count"] == "none" for v in streets)
    assert all((v["vehicles_a_day"] is None) == (v["count"] == "none") for v in streets)


def test_the_method_quotes_the_check_of_the_match():
    m = json.loads((ROOT / "results/traffic_match.json").read_text())
    text = " ".join((ROOT / "docs/METHOD.md").read_text().split())
    a, b = m["matched_along_the_road"], m["matched_by_distance_alone"]
    assert f"For {a['schools']:,} schools" in text and f"on our map {a['agree']:.0%} of the time" in text
    assert f"by distance alone it is {b['agree']:.0%}" in text and a["agree"] > b["agree"]


def test_the_rebuild_steps_ask_for_what_they_import():
    text = (ROOT / "pyproject.toml").read_text()
    assert "parquet" not in (ROOT / "scripts/build_traffic.py").read_text() or '"pyarrow"' in text
