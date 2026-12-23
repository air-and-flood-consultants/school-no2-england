"""Write docs/index.html, the demo page.

    python scripts/make_map.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from page import SEQUENTIAL, bars, legend, render, table  # noqa: E402
from school_no2 import tables, tool  # noqa: E402


def main():
    s = tables.schools().sort_values("no2")
    m = json.loads((ROOT / "results/metrics.json").read_text())
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(s.e.to_numpy(), s.n.to_numpy())
    band = np.digitize(s.no2, [5, 10, 15, 20])
    councils = sorted(s.council.unique())
    number = {c: i for i, c in enumerate(councils)}
    how = list(tool.COUNTS)
    roads = [
        [] if v is None else [v["metres"], 3] if v["traffic"]["how"] == "none" else
        [v["metres"], how.index(v["traffic"]["how"]), v["traffic"]["vehicles_a_day"], v["traffic"]["road"], v["traffic"]["count_point_metres_away"], int(v["slip_road"])]
        for v in tool.roads_beside(s[["e", "n"]].to_numpy(float))
    ]
    points = [
        [round(x, 4), round(y, 4), int(b), r.name_, number[r.council], r.no2, r.low, r.high, round(r.no2 - r.background, 1), road]
        for x, y, b, r, road in zip(lon, lat, band, s.rename(columns={"name": "name_"}).itertuples(), roads)
    ]
    print({k: sum(1 for v in roads if v and v[1] == i) for i, k in enumerate(how)}, "no main road within 1 km:", sum(not v for v in roads))
    js = f"""
const C={json.dumps(SEQUENTIAL)};
const HOW={json.dumps(["counted in 2024", "estimated by DfT for 2024", "borrowed from elsewhere on that road"])};
const num=v=>v.toLocaleString('en-GB');
const road=r=>!r.length?{{'Nearest main road':'none within 1 km'}}:{{'Nearest main road':r[0]+' m away'+(r[5]?' (slip road)':''),'Vehicles a day':r[1]===3?'no 2024 figure on that road number within 10 km':num(r[2])+' on the '+r[3]+(r[5]?' through road':'')+', '+HOW[r[1]]+', count point '+num(r[4])+' m away'}};
const say=q=>tip({{'School':q[3],'Council':DATA.councils[q[4]],'NO2, µg/m³':q[5],'Likely range':q[6]+' to '+q[7],'Of which from main roads nearby':q[8],...road(q[9])}});
const dots=DATA.points.map(q=>L.circleMarker([q[1],q[0]],{{radius:2,stroke:false,fillColor:C[q[2]],fillOpacity:.9}}).bindTooltip(()=>say(q)).addTo(map));
const open=q=>L.popup().setLatLng([q[1],q[0]]).setContent(say(q)).openOn(map);
dots.forEach((d,i)=>d.on('click',()=>{{d.closeTooltip();open(DATA.points[i])}}));
map.on('zoomend',()=>{{const z=map.getZoom(),r=z<8?2:z<11?3:z<13?5:8;dots.forEach(d=>d.setRadius(r))}});
const box=document.getElementById('find'),said=document.getElementById('found');
box.addEventListener('change',()=>{{const w=box.value.toLowerCase().split(/[\\s,]+/).filter(Boolean);if(!w.length)return;
const hit=DATA.points.filter(q=>{{const t=(q[3]+' '+DATA.councils[q[4]]).toLowerCase();return w.every(v=>t.includes(v))}});
if(!hit.length){{said.textContent='No school matches.';return}}
const q=hit[hit.length-1];said.textContent=hit.length>1?hit.length+' match. Showing the one with the highest NO2. Add the council to narrow it down.':'';
map.setView([q[1],q[0]],15);open(q)}});
"""
    town, spot = m["unseen_towns_2024"], m["unseen_spots_2024"]
    t = json.loads((ROOT / "results/traffic.json").read_text())["unseen_towns_2024"]["defra_roadside"]
    show = [
        ("Defra's background map", "defra_background_map", True),
        ("Defra's background and roadside maps together", "defra_background_and_roadside_maps", True),
        ("Both maps, adjusted to nearby monitors", "defra_maps_with_kriging", True),
        ("Random Forest", "random_forest", True),
        ("This model", "this_model", False),
    ]
    g = s.groupby("council")
    top = s.groupby("council").tail(1).set_index("council")
    rows = [
        [c, f"{len(d):,}", f"{d.no2.mean():.1f}", int((d.no2 > 10).sum()), int((d.no2 > 20).sum()), f"{top.name[c][:44]} ({top.no2[c]})"]
        for c, d in sorted(g, key=lambda v: -v[1].no2.mean())
    ]
    e, f = m["schools"]["england"], m["free_meals"]
    page = render(
        title="How much nitrogen dioxide is there at England's schools?",
        lede=f"Estimated yearly average for 2024 at {e['schools']:,} schools and colleges. The World Health Organization guideline is 10 µg/m³ and the "
        "legal limit in England is 40. These are estimates with a range, not measurements. Tap a school for its range and the traffic on its nearest main road."
        '</p><p class="lede"><label>Find a school: <input id="find" type="search" placeholder="Name, or name and council" '
        'style="font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:6px;width:min(340px,100%)"></label> <span id="found"></span>',
        tiles=[
            (f"{e['estimated_above']['who_guideline_10'] / e['schools']:.0%}", "of schools are estimated to be above the WHO guideline of 10"),
            (f"{e['estimated_above']['who_interim_20']:,}", f"schools are estimated above 20, {m['schools']['london']['estimated_above']['who_interim_20']} of them in London. This count is uncertain"),
            (f"{f[4]['mean_no2']} against {f[0]['mean_no2']}", "µg/m³ estimated at the fifth of state schools with most and fewest pupils on free meals"),
        ],
        data={"points": points, "councils": councils},
        map_js=js,
        legend_html=legend(list(zip(SEQUENTIAL, ["under 5 µg/m³", "5 to 10", "10 to 15", "15 to 20", "over 20"]))),
        body="<h2>How far out is each method beside a road?</h2><p class=\"lede\">Typical error in µg/m³ at Defra's roadside monitors, in towns left out of "
        "the fit. Shorter is better.</p>"
        + bars([(n, town[k]["defra_roadside"]["typical_error"], base) for n, k, base in show], top=12, fmt="{:.1f}")
        + f"<p class=\"lede\" style=\"margin-top:12px\">We also tried adding the number of vehicles on each road. In the forms we tried it did not help: the error beside roads was "
        f"{t['with_traffic_added']['typical_error']:.2f} with counts and {t['this_model']['typical_error']:.2f} without. So the counts you see for each school are for "
        "information and are not part of its estimate.</p>"
        "<h2>And away from roads?</h2><p class=\"lede\">The same at Defra's background monitors, which are more like most schools.</p>"
        + bars([(n, town[k]["defra_background"]["typical_error"], base) for n, k, base in show], top=12, fmt="{:.1f}")
        + "<h2>By council</h2>"
        + table(["Council", "Schools", "Average NO2", "Above 10", "Above 20", "Highest"], rows),
        footer="Indicative screening from open data, not a measurement and not an air quality assessment. The model does not use traffic counts or know how narrow a street is, and "
        "beside the worst streets the real figure can be up to twice as high. &copy; Crown 2026 copyright Defra via uk-air.defra.gov.uk, licenced under the Open Government Licence (OGL). Contains Department "
        "for Education and Department for Transport data under the Open Government Licence v3.0 and OS data &copy; Crown copyright and database right 2026. Built by Air &amp; Flood "
        "Consultants. Code: Apache 2.0.",
        centre=(52.9, -1.6),
        zoom=6,
    )
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/index.html").write_text(page)
    print(f"docs/index.html {len(page) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
