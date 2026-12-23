"""Command line: school-no2 school | council | place"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .tool import NotFound, council, place, school


def _chances(c):
    return (
        f"Chance of being above: the WHO guideline of 10, {c['who_guideline_10']:.0%}; 20, {c['who_interim_20']:.0%}; "
        f"the legal limit of 40, {c['legal_40']:.0%}."
    )


def _parts(r):
    lo, hi = r["likely_range"]
    print(f"NO2 in 2024: about {r['no2']} ug/m3 (likely {lo} to {hi}).")
    print(f"Of that, {r['from_background']} is the background and {r['from_main_roads_nearby']} comes from main roads nearby.")
    print(_chances(r["chance_above"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="school-no2", description="Nitrogen dioxide at every school in England, from open data.")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--json", action="store_true", help="print the full answer as JSON")
    either = argparse.ArgumentParser(add_help=False)
    either.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("school", help="one school, by name, postcode or URN", parents=[either])
    s.add_argument("query")
    s.add_argument("--council")
    c = sub.add_parser("council", help="a council area's schools, highest NO2 first", parents=[either])
    c.add_argument("name")
    c.add_argument("--top", type=int, default=10)
    p = sub.add_parser("place", help="any spot in England: easting northing, or latitude longitude", parents=[either])
    p.add_argument("x", type=float)
    p.add_argument("y", type=float)
    a = ap.parse_args(argv)
    try:
        r = school(a.query, a.council) if a.cmd == "school" else council(a.name, a.top) if a.cmd == "council" else place(a.x, a.y)
    except NotFound as e:
        print(e, file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
        return 0
    if "choose_one" in r:
        print(f"{r['matches']} schools match. Use the number (URN) or add --council:")
        for m in r["choose_one"]:
            print(f"  {m['urn']}  {m['school']}, {m['council']}, {m['postcode']}")
        return 0
    if a.cmd == "council":
        above = r["estimated_above"]
        print(f"{r['council']}: {r['schools']} schools, {r['pupils']:,} pupils, average NO2 {r['mean_no2']} ug/m3.")
        print(f"Estimated above 10: {above['who_guideline_10']}. Above 20: {above['who_interim_20']}. Above 40: {above['legal_40']}.")
        print(f"  {'School':<46}{'NO2':>6}{'Likely range':>16}{'From roads':>12}{'Pupils':>8}")
        for m in r["highest"]:
            lo, hi = m["likely_range"]
            print(f"  {m['school'][:45]:<46}{m['no2']:>6}{f'{lo} to {hi}':>16}{m['from_main_roads_nearby']:>12}{m['pupils'] or '':>8}")
    else:
        if a.cmd == "school":
            print(f"{r['school']}, {r['council']}, {r['postcode']} (URN {r['urn']})")
        _parts(r)
        if r.get("nearest_main_road"):
            print(f"Nearest main road: {r['nearest_main_road']['kind']}, {r['nearest_main_road']['metres']} m from the point used.")
        if "no2_by_metres_from_that_road" in r:
            print("By distance from the middle of that road: " + ", ".join(f"{k} m: {v}" for k, v in r["no2_by_metres_from_that_road"].items()) + ".")
    print(r["note"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
