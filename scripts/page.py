"""The demo page: one self-contained HTML file with a map, a few headline numbers and a table.

Shared shape across Air & Flood Consultants' open geoinformatics repos. ``render`` returns the page; the caller supplies the
map layers as JavaScript that uses the ready-made ``map``, ``tip`` and ``DATA``.
"""

from __future__ import annotations

import html
import json

SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
"""One blue ramp, light to dark, for "how much"."""

CSS = """
:root{--surface:#fff;--page:#f6f7f8;--ink:#191919;--ink2:#5c5c5c;--line:#e3e5e8;--s1:#257de0;--s2:#f47230;--s3:#00b894}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1120px;margin:0 auto;padding:28px 20px 56px}h1{font-size:28px;line-height:1.2;margin:0 0 8px}h2{font-size:19px;margin:34px 0 8px}
.lede{color:var(--ink2);max-width:72ch;margin:0 0 20px}.tiles{display:flex;flex-wrap:wrap;gap:12px;margin:0 0 18px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:12px 16px;flex:1 1 200px}
.tile b{display:block;font-size:26px;line-height:1.2}.tile span{color:var(--ink2);font-size:14px}
#map{height:560px;border:1px solid var(--line);border-radius:8px;background:#eef0f2}.leaflet-tile-pane{filter:grayscale(1) opacity(.55)}.leaflet-tooltip{white-space:normal;width:max-content;max-width:min(280px,60vw)}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;margin:10px 0 0;font-size:14px;color:var(--ink2);align-items:center}
.legend i{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:6px;vertical-align:-2px}
.legend i.dot{border-radius:50%;border:2px solid #191919;background:#fff}
.wrap{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 12px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{cursor:pointer;color:var(--ink2);font-weight:600}tr:last-child td{border-bottom:0}
.bars{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.bar{display:grid;grid-template-columns:minmax(150px,260px) 1fr 62px;gap:10px;align-items:center;margin:8px 0;font-size:14px}
.bar div{height:16px;background:var(--s1);border-radius:0 4px 4px 0}.bar.base div{background:#a9b0b8}
.bar b{font-weight:600}footer{margin-top:36px;color:var(--ink2);font-size:13px}a{color:#1757ac}
@media(max-width:600px){#map{height:420px}h1{font-size:23px}}
"""

SORT = """
document.querySelectorAll('table').forEach(t=>t.querySelectorAll('th').forEach((h,i)=>h.addEventListener('click',()=>{
const b=t.tBodies[0],up=h.dataset.up!=='1';h.dataset.up=up?'1':'0';
const v=r=>{const x=r.cells[i].textContent.replace(/[,%]/g,'');return isNaN(parseFloat(x))?x:parseFloat(x)};
[...b.rows].sort((p,q)=>(v(p)>v(q)?1:v(p)<v(q)?-1:0)*(up?1:-1)).forEach(r=>b.appendChild(r))})));
"""


def table(headers, rows) -> str:
    """A sortable table. Cells are escaped."""
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in headers)
    b = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def bars(rows, top=1.0, fmt="{:.0%}") -> str:
    """Horizontal bars: ``(label, value, is_baseline)``. Baselines are grey."""
    out = []
    for label, value, base in rows:
        w = max(0.5, 100 * value / top)
        out.append(
            f'<div class="bar{" base" if base else ""}"><span>{html.escape(label)}</span>'
            f'<div style="width:{w:.1f}%"></div><b>{fmt.format(value)}</b></div>'
        )
    return f'<div class="bars">{"".join(out)}</div>'


def legend(items) -> str:
    """``(colour or "dot", label)`` pairs."""
    k = "".join(
        f'<span><i class="dot"></i>{html.escape(t)}</span>' if c == "dot" else f'<span><i style="background:{c}"></i>{html.escape(t)}</span>'
        for c, t in items
    )
    return f'<div class="legend">{k}</div>'


def render(*, title, lede, tiles, data, map_js, legend_html, body, footer, centre=(51.5, -0.12), zoom=10) -> str:
    t = "".join(f'<div class="tile"><b>{html.escape(v)}</b><span>{html.escape(k)}</span></div>' for v, k in tiles)
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en-GB"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<style>{CSS}</style></head><body><main>
<h1>{html.escape(title)}</h1><p class="lede">{lede}</p><div class="tiles">{t}</div>
<div id="map" role="img" aria-label="Map. The table below holds the same results."></div>{legend_html}
{body}
<footer>{footer}</footer></main>
<script>const DATA={payload};
const map=L.map('map',{{scrollWheelZoom:false,preferCanvas:true}}).setView([{centre[0]},{centre[1]}],{zoom});
L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:18,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);
const tip=o=>Object.entries(o).map(([k,v])=>`${{k}}: <b>${{String(v).replace(/[<&]/g,c=>c==='<'?'&lt;':'&amp;')}}</b>`).join('<br>');
{map_js}
{SORT}</script></body></html>
"""
