"""Case file: a self-contained HTML investigation report for one person (open in a browser, print to PDF).

    python casefile.py P-0007            # writes runs/cases/P-0007.html
"""
import base64
import html
import os
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import analytics
import config
from db import get_db

TZ = ZoneInfo(config.LOCAL_TZ)
SEV_COLOR = {"high": "#ff4d6d", "medium": "#ffb020", "low": "#4dabf7"}


def _img(data, cls=""):
    if not data:
        return ""
    return f'<img class="{cls}" src="data:image/jpeg;base64,{base64.b64encode(bytes(data)).decode()}">'


def _t(dt, fmt="%d %b %Y, %H:%M:%S"):
    return dt.astimezone(TZ).strftime(fmt) if dt else "-"


def build_case_html(db, gid, analyst_note=""):
    person = db.identities.find_one({"_id": gid})
    if not person:
        raise ValueError(f"unknown person {gid}")
    path = analytics.person_path(db, gid)
    snaps = {d["_id"]: d.get("snapshot") for d in
             db.tracklets.find({"globalId": gid}, {"snapshot": 1})}
    alerts = list(db.alerts.find({"globalId": gid}).sort("ts", 1))
    risk = analytics.risk_of(db, gid)
    site = config.SITES.get(person.get("site"), {})
    cams = {c["_id"]: c for c in db.cameras.find()}
    e = html.escape

    alert_rows = "".join(
        f'<tr><td><span class="sev" style="background:{SEV_COLOR.get(a.get("severity"), "#888")}">'
        f'{e(a.get("severity", "").upper())}</span></td><td>{e(a["type"].replace("_", " "))}</td>'
        f'<td>{e(a["message"])}</td><td>{_t(a["ts"], "%H:%M:%S")}</td></tr>' for a in alerts) or \
        '<tr><td colspan="4" class="muted">No alerts linked to this person.</td></tr>'

    steps = []
    for i, s in enumerate(path, 1):
        how = (f"matched to previous sighting, score {s['matchScore']:.3f}" if s.get("matchScore")
               else "first sighting (new identity)")
        steps.append(
            f'<div class="step"><div class="num">{i}</div><div class="evidence">{_img(snaps.get(s["_id"]), "snap")}'
            f'</div><div class="info"><b>{e(s["camName"])}</b><br>{_t(s["startTs"], "%H:%M:%S")} &rarr; '
            f'{_t(s["endTs"], "%H:%M:%S")} &middot; {s["dwellSec"]} s in view<br><span class="muted">{how}</span>'
            f'</div></div>')

    types = {}
    for t in risk.get("types", []):
        types[t] = types.get(t, 0) + 1
    chips = "".join(f'<span class="chip">{e(t.replace("_", " "))} &times;{n}</span>' for t, n in types.items())
    r = risk.get("risk", 0)
    rcolor = "#ff4d6d" if r >= 60 else "#ffb020" if r >= 30 else "#2fbf71"
    now = datetime.now(timezone.utc)
    case_no = f"CC-{now.astimezone(TZ):%Y%m%d}-{gid}"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Case file {e(gid)}</title>
<style>
body{{font-family:Segoe UI,system-ui,sans-serif;margin:0;background:#f4f6fa;color:#172033}}
.page{{max-width:900px;margin:24px auto;background:#fff;padding:36px 44px;border-radius:14px;
box-shadow:0 4px 24px rgba(0,0,0,.08)}}
.top{{display:flex;justify-content:space-between;align-items:flex-start;border-bottom:3px solid #172033;
padding-bottom:14px}}
.brand{{font-weight:800;letter-spacing:3px;color:#0b6bcb}} h1{{margin:4px 0 0;font-size:26px}}
.muted{{color:#6b7488}} .grid{{display:grid;grid-template-columns:110px 1fr 170px;gap:22px;margin:22px 0}}
.mug{{width:96px;height:192px;object-fit:cover;border-radius:10px;border:1px solid #dde}}
.risk{{text-align:center;border-radius:12px;padding:14px;background:#f7f8fb}}
.risk b{{font-size:44px;color:{rcolor}}} .chip{{display:inline-block;background:#eef3ff;color:#0b4fa0;
border-radius:20px;padding:3px 10px;margin:3px 4px 0 0;font-size:12px}}
table{{width:100%;border-collapse:collapse;font-size:14px}} td,th{{padding:7px 8px;border-bottom:1px solid #eceff4;
text-align:left}} .sev{{color:#fff;border-radius:6px;padding:2px 7px;font-size:11px;font-weight:700}}
h2{{font-size:17px;margin:28px 0 10px;text-transform:uppercase;letter-spacing:1px;color:#0b6bcb}}
.step{{display:flex;gap:16px;align-items:center;padding:10px 0;border-bottom:1px dashed #e3e6ee}}
.num{{width:30px;height:30px;border-radius:50%;background:#172033;color:#fff;display:flex;align-items:center;
justify-content:center;font-weight:700;flex:none}} .snap{{width:260px;border-radius:8px;border:1px solid #dde}}
.note{{background:#fffbea;border-left:4px solid #ffb020;padding:10px 14px;border-radius:6px}}
.foot{{margin-top:30px;font-size:12px;color:#6b7488;border-top:1px solid #e3e6ee;padding-top:12px}}
@media print{{body{{background:#fff}} .page{{box-shadow:none;margin:0}}}}
</style></head><body><div class="page">
<div class="top"><div><div class="brand">CROSSCAM &middot; CASE FILE</div><h1>Person {e(gid)}</h1>
<div class="muted">{e(site.get("name", ""))} &middot; {e(site.get("place", ""))}</div></div>
<div style="text-align:right"><b>{case_no}</b><br><span class="muted">generated {_t(now)}</span></div></div>
<div class="grid"><div>{_img(person.get("thumbnail"), "mug")}</div>
<div><table>
<tr><td class="muted">First seen</td><td>{_t(person.get("firstSeen"))}</td></tr>
<tr><td class="muted">Last seen</td><td>{_t(person.get("lastSeen"))} at {e(cams.get(person.get("lastCamera"), {}).get("name", "-"))}</td></tr>
<tr><td class="muted">Cameras</td><td>{e(", ".join(cams.get(c, {}).get("name", c) for c in person.get("cameras", [])))}</td></tr>
<tr><td class="muted">Camera visits</td><td>{person.get("numTracklets", len(path))}</td></tr>
<tr><td class="muted">Watchlist</td><td>{"YES" if person.get("watchlist") else "no"}</td></tr>
</table><div style="margin-top:8px">{chips}</div></div>
<div class="risk"><div class="muted">RISK SCORE</div><b>{r}</b><div class="muted">/ 100 &middot; {risk.get("alerts", 0)} alerts</div></div></div>
{f'<div class="note"><b>Analyst note:</b> {e(analyst_note)}</div>' if analyst_note else ''}
<h2>Alerts</h2><table><tr><th>Severity</th><th>Type</th><th>What happened</th><th>Time</th></tr>{alert_rows}</table>
<h2>Movement timeline &amp; evidence</h2>{"".join(steps) or '<p class="muted">No visits stored.</p>'}
<div class="foot">Identities are produced automatically by appearance Re-ID (OSNet) and space-time reasoning in
MongoDB; they are investigative leads, not proof of identity. No face recognition is used. Raw sightings expire
after {config.RETENTION_DAYS} days. Footage: {e(site.get("credit", ""))}.</div>
</div></body></html>"""


def write_case(db, gid, note=""):
    out_dir = os.path.join(config.RUNS_DIR, "cases")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{gid}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_case_html(db, gid, note))
    return path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python casefile.py P-0001")
    print(write_case(get_db(), sys.argv[1]))
