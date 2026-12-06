"""CrossCam command centre:  streamlit run dashboard.py"""
import base64
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

import analytics
import config
from casefile import build_case_html
from db import get_db, to_bson_vector

st.set_page_config(page_title="CrossCam · Command Centre", page_icon="🎥", layout="wide")
db = get_db()
TZ = ZoneInfo(config.LOCAL_TZ)
SEV = {"high": "#ff4d6d", "medium": "#ffb020", "low": "#4dabf7"}
ICON = {"theft_incident": "🛍️", "object_taken": "🎒", "unattended_object": "🧳", "watchlist": "🚨",
        "after_hours": "🌙", "revisit": "🔁", "loitering": "⏳"}

st.markdown("""
<style>
.block-container{padding-top:1.2rem;max-width:1500px}
h1,h2,h3{letter-spacing:.3px}
.cc-hero{display:flex;align-items:center;justify-content:space-between;padding:14px 22px;border-radius:16px;
 background:linear-gradient(120deg,#0f1b3d 0%,#122a55 55%,#0e3b5e 100%);border:1px solid #1f3b6b;margin-bottom:14px}
.cc-hero .t{font-size:30px;font-weight:800;color:#fff}
.cc-hero .t span{color:#38bdf8}
.cc-hero .s{color:#9fb3d9;font-size:14px}
.live{display:inline-flex;align-items:center;gap:8px;background:#1b0d16;border:1px solid #5b1b2c;color:#ff8fa3;
 padding:6px 14px;border-radius:30px;font-weight:700;font-size:13px}
.dot{width:9px;height:9px;border-radius:50%;background:#ff4d6d;box-shadow:0 0 0 0 rgba(255,77,109,.7);
 animation:pulse 1.6s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(255,77,109,.6)}70%{box-shadow:0 0 0 10px rgba(255,77,109,0)}
 100%{box-shadow:0 0 0 0 rgba(255,77,109,0)}}
.kpi{background:#131a2e;border:1px solid #223055;border-radius:14px;padding:14px 16px;height:100%}
.kpi .l{color:#8ea0c4;font-size:12px;text-transform:uppercase;letter-spacing:1.2px}
.kpi .v{color:#fff;font-size:30px;font-weight:800;line-height:1.2}
.kpi .d{color:#6f80a6;font-size:12px}
.alert{display:flex;gap:12px;align-items:center;background:#121a2f;border:1px solid #223055;border-left:5px solid;
 border-radius:12px;padding:10px 12px;margin-bottom:8px}
.alert img{width:34px;height:68px;object-fit:cover;border-radius:6px}
.alert .m{color:#e6ebf5;font-size:14px}
.alert .x{color:#7d8db3;font-size:12px}
.badge{font-size:11px;font-weight:800;padding:2px 8px;border-radius:6px;color:#0b1020}
.poi{background:#131a2e;border:1px solid #223055;border-radius:14px;padding:10px;text-align:center}
.poi img{width:64px;height:128px;object-fit:cover;border-radius:8px;border:2px solid #223055}
.poi .g{font-weight:800;color:#fff;margin-top:4px}
.bar{height:7px;border-radius:5px;background:#1d2742;overflow:hidden;margin:6px 4px 2px}
.bar>div{height:100%;border-radius:5px}
.step{display:flex;gap:14px;align-items:center;background:#121a2f;border:1px solid #223055;border-radius:12px;
 padding:8px 12px;margin-bottom:8px}
.step .n{width:28px;height:28px;border-radius:50%;background:#38bdf8;color:#0b1020;font-weight:800;display:flex;
 align-items:center;justify-content:center;flex:none}
.step img{width:240px;border-radius:8px}
.muted{color:#7d8db3}
/* clickable alert cards: an invisible button covers the whole card */
[class*="st-key-alertwrap_"]{position:relative}
[class*="st-key-alertwrap_"]:hover .alert{border-color:#38bdf8;background:#16223f}
[class*="st-key-alertbtn_"]{position:absolute;inset:0;z-index:2}
[class*="st-key-alertbtn_"] div,[class*="st-key-alertbtn_"] button{width:100%;height:100%}
[class*="st-key-alertbtn_"] button{opacity:0;cursor:pointer}
.st-key-focusbox{border:2px solid #38bdf8;border-radius:14px;padding:12px 14px;background:#0f1b33;
 box-shadow:0 0 0 4px rgba(56,189,248,.18)}
.pill{display:inline-block;background:#16223f;border:1px solid #2a3c66;color:#9fc3ff;border-radius:20px;
 padding:2px 10px;margin:2px 4px 2px 0;font-size:12px}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------------ helpers
def lt(dt, fmt="%H:%M:%S"):
    return dt.astimezone(TZ).strftime(fmt) if dt else "-"


def b64(data):
    return base64.b64encode(bytes(data)).decode() if data else ""


def img_tag(data, style=""):
    return f'<img style="{style}" src="data:image/jpeg;base64,{b64(data)}">' if data else ""


def risk_color(r):
    return "#ff4d6d" if r >= 60 else "#ffb020" if r >= 30 else "#2fbf71"


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="d">{sub}</div></div>', unsafe_allow_html=True)


def site_filter(field="site"):
    return {field: SITE} if SITE else {}


def cam_names():
    return {c["_id"]: c["name"] for c in db.cameras.find({}, {"name": 1})}


@st.cache_data(ttl=600, show_spinner=False)
def camera_background(cam_id):
    """A frame from the middle of the camera's video, for heatmaps."""
    cam = config.CAMERA_BY_ID.get(cam_id)
    if not cam:
        return None
    cap = cv2.VideoCapture(config.video_path(cam))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * 0.3))
    ok, frame = cap.read()
    return frame if ok else None


TAB_NAMES = ["🛰️ Command Centre", "🕵️ Persons of Interest", "🛍️ Theft & Objects", "📷 Search by Photo",
             "📊 Analytics", "🧠 How it works"]
PERSONS_TAB, THEFT_TAB = TAB_NAMES[1], TAB_NAMES[2]


def alert_target(a):
    """Where clicking an alert should take you: the theft, the object event, or the person."""
    if a.get("incidentId"):
        return {"tab": THEFT_TAB, "incident": a["incidentId"]}
    if a.get("objectEventId"):
        return {"tab": THEFT_TAB, "object": a["objectEventId"]}
    if a.get("globalId"):
        return {"tab": PERSONS_TAB, "person": a["globalId"]}
    return None


def alert_card(a, names, thumbs, key_prefix=None):
    color = SEV.get(a.get("severity"), "#888")
    who = a.get("globalId") or ""
    pic = img_tag(thumbs.get(who)) if who else ""
    html = (f'<div class="alert" style="border-left-color:{color}">{pic}<div style="flex:1">'
            f'<div class="m">{ICON.get(a["type"], "⚠️")} {a["message"]}</div>'
            f'<div class="x"><span class="badge" style="background:{color}">{a.get("severity", "").upper()}</span>'
            f' &nbsp;{a["type"].replace("_", " ")} · {names.get(a["cameraId"], a["cameraId"])} · {lt(a["ts"])}</div>'
            f'</div></div>')
    target = alert_target(a) if key_prefix else None
    if not target:
        st.markdown(html, unsafe_allow_html=True)
        return
    with st.container(key=f"alertwrap_{key_prefix}_{a['_id']}"):
        st.markdown(html, unsafe_allow_html=True)
        if st.button("Open", key=f"alertbtn_{key_prefix}_{a['_id']}"):
            st.session_state["_goto"] = target  # applied before the tabs are drawn on the next run
            st.rerun(scope="app")


# ------------------------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🎥 CrossCam")
    st.caption("Cross-camera person re-identification & theft analytics on MongoDB")
    site_keys = [None] + list(config.SITES)
    SITE = st.radio("Site", site_keys, format_func=lambda k: "🌐 All sites" if k is None else
                    {"store": "🛍️ ", "campus": "🎒 ", "terrace": "🚶 "}.get(k, "") + config.SITES[k]["name"])
    if SITE:
        info = config.SITES[SITE]
        st.markdown(f"**{info['place']}**  \n{info['story']}")
        st.caption(f"Footage: {info['credit']}")
    st.divider()
    auto = st.toggle("Live refresh (5 s)", value=False, help="Re-query MongoDB every 5 seconds while ingest runs")
    st.caption(f"DB `{config.DB_NAME}` · Re-ID threshold {config.APP_THRESHOLDS['osnet_x0_25_msmt17']:.2f}")

site_name = config.SITES[SITE]["name"] if SITE else "All sites"
st.markdown(f"""<div class="cc-hero"><div><div class="t">Cross<span>Cam</span> Command Centre</div>
<div class="s">{site_name} · one identity per person across every camera · MongoDB Vector Search + change streams</div>
</div><div class="live"><div class="dot"></div>LIVE · {datetime.now(TZ):%d %b %H:%M}</div></div>""",
            unsafe_allow_html=True)

goto = st.session_state.pop("_goto", None)
if goto:  # an alert was clicked: switch tab and focus its subject (must happen before the widgets exist)
    st.session_state["main_tab"] = goto["tab"]
    st.session_state["focus"] = goto
    if goto.get("person"):
        st.session_state["person_pick"] = goto["person"]
tabs = st.tabs(TAB_NAMES, key="main_tab", on_change="rerun")


# ------------------------------------------------------------------------------------------------ COMMAND CENTRE
@st.fragment(run_every=5 if auto else None)
def command_centre():
    names = cam_names()
    tf = site_filter()
    cams = db.cameras.count_documents(tf)
    people = len(db.tracklets.distinct("globalId", {"globalId": {"$ne": None}, **tf}))
    visits = db.tracklets.count_documents(tf)
    links = db.transitions.count_documents(tf)
    open_alerts = db.alerts.count_documents({"acknowledged": False, **tf})
    high = db.alerts.count_documents({"acknowledged": False, "severity": "high", **tf})
    incidents = db.incidents.count_documents(tf)
    objects = db.object_events.count_documents(tf)
    cols = st.columns(6)
    kpi(cols[0], "Cameras", cams, f"{len(config.SITES) if not SITE else 1} site(s)")
    kpi(cols[1], "People identified", people, f"from {visits} camera visits")
    kpi(cols[2], "Cross-camera links", links, "same person, different view")
    kpi(cols[3], "Open alerts", open_alerts, f"{high} high severity")
    kpi(cols[4], "Theft incidents", incidents, "reported (store)")
    kpi(cols[5], "Object events", objects, "unattended / taken")
    st.write("")

    left, right = st.columns([1.7, 1])
    with left:
        st.subheader("Video wall")
        sites = [SITE] if SITE else list(config.SITES)
        wall_site = sites[0] if len(sites) == 1 else st.segmented_control(
            "Site", sites, default=sites[0], format_func=lambda k: config.SITES[k]["name"], label_visibility="collapsed")
        path = os.path.join(config.RUNS_DIR, "videos", f"{wall_site}.mp4")
        if wall_site and os.path.exists(path):
            st.video(path)
            st.caption("Rendered from MongoDB's decisions: each colour/label is one global person ID on every camera. "
                       "Yellow = watched objects. Red frame = reported shoplifting.")
        else:
            st.info("No video wall yet. Run `python render.py` after ingest + matcher.")
    with right:
        st.subheader("Alert feed")
        alerts = list(db.alerts.find({"acknowledged": False, **tf}).sort([("severity", 1), ("ts", -1)]).limit(60))
        order = {"high": 0, "medium": 1, "low": 2}
        alerts.sort(key=lambda a: (order.get(a.get("severity"), 3), -a["ts"].timestamp()))
        gids = {a["globalId"] for a in alerts if a.get("globalId")}
        thumbs = {p["_id"]: p.get("thumbnail") for p in db.identities.find({"_id": {"$in": list(gids)}}, {"thumbnail": 1})}
        box = st.container(height=520)
        with box:
            if not alerts:
                st.caption("No open alerts.")
            st.caption("Click an alert to open it.")
            for a in alerts[:40]:
                alert_card(a, names, thumbs, key_prefix="feed")
        if alerts and st.button("Acknowledge all shown", use_container_width=True):
            db.alerts.update_many({"_id": {"$in": [a["_id"] for a in alerts]}}, {"$set": {"acknowledged": True}})
            st.rerun()

    st.subheader("Top persons of interest")
    board = analytics.risk_board(db, SITE, limit=8)
    if not board:
        st.caption("No risk signals yet.")
    else:
        cols = st.columns(len(board))
        for col, r in zip(cols, board):
            col.markdown(
                f'<div class="poi">{img_tag(r["person"].get("thumbnail"))}<div class="g">{r["_id"]}</div>'
                f'<div class="bar"><div style="width:{r["risk"]}%;background:{risk_color(r["risk"])}"></div></div>'
                f'<div class="muted" style="font-size:12px">risk {r["risk"]} · {r["alerts"]} alerts</div></div>',
                unsafe_allow_html=True)

    st.subheader("Latest cross-camera hand-overs")
    trs = list(db.transitions.find(tf).sort("createdAt", -1).limit(6))
    if not trs:
        st.caption("No cross-camera matches yet.")
    for tr in trs:
        a = db.tracklets.find_one({"_id": tr["fromTracklet"]}, {"thumbnail": 1}) or {}
        b = db.tracklets.find_one({"_id": tr["toTracklet"]}, {"thumbnail": 1}) or {}
        st.markdown(
            f'<div class="step">{img_tag(a.get("thumbnail"), "width:34px;height:68px;object-fit:cover;border-radius:6px")}'
            f'<span style="font-size:22px">➜</span>'
            f'{img_tag(b.get("thumbnail"), "width:34px;height:68px;object-fit:cover;border-radius:6px")}'
            f'<div><b>{tr["globalId"]}</b> · {names.get(tr["fromCam"], tr["fromCam"])} → '
            f'{names.get(tr["toCam"], tr["toCam"])} · gap {tr["gapSec"]:.0f}s<br><span class="muted">appearance '
            f'{tr["appScore"]:.3f} · transit {tr["timeScore"]:.2f} · fused {tr["fused"]:.3f}</span></div></div>',
            unsafe_allow_html=True)


with tabs[0]:
    command_centre()


# ------------------------------------------------------------------------------------------------ PERSONS
with tabs[1]:
    names = cam_names()
    board = {r["_id"]: r for r in analytics.risk_board(db, SITE, limit=1000)}
    people = list(db.identities.find(site_filter(), {"thumbnail": 1, "cameras": 1, "numTracklets": 1, "lastSeen": 1,
                                                     "watchlist": 1}).sort("lastSeen", -1))
    if not people:
        st.info("No identities yet. Run ingest.py and matcher.py.")
    else:
        people.sort(key=lambda p: (-board.get(p["_id"], {}).get("risk", 0), -p.get("numTracklets", 0)))
        c1, c2 = st.columns([2, 1])
        only_risky = c2.toggle("Only people with alerts", value=bool(board))
        shown = [p for p in people if not only_risky or p["_id"] in board] or people
        pick = st.session_state.get("person_pick")
        if pick and pick not in {p["_id"] for p in shown}:  # opened from an alert but filtered out: keep it
            extra = db.identities.find_one({"_id": pick}, {"thumbnail": 1, "cameras": 1, "numTracklets": 1})
            if extra:
                shown.insert(0, extra)
            else:
                st.session_state.pop("person_pick")
        labels = {p["_id"]: f"{p['_id']} · risk {board.get(p['_id'], {}).get('risk', 0)} · "
                            f"{len(p.get('cameras', []))} cameras · {p.get('numTracklets', 0)} visits" for p in shown}
        gid = c1.selectbox("Person", list(labels), format_func=labels.get, key="person_pick")
        person = db.identities.find_one({"_id": gid})
        risk = board.get(gid, {"risk": 0, "alerts": 0, "types": []})

        top = st.columns([1, 2.2, 1.2])
        with top[0]:
            st.markdown(f'<div class="poi">{img_tag(person.get("thumbnail"), "width:96px;height:192px")}'
                        f'<div class="g" style="font-size:20px">{gid}</div></div>', unsafe_allow_html=True)
        with top[1]:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=risk["risk"], title={"text": "Risk score"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": risk_color(risk["risk"])},
                       "steps": [{"range": [0, 30], "color": "#14301f"}, {"range": [30, 60], "color": "#3a2c0c"},
                                 {"range": [60, 100], "color": "#3d1220"}]}))
            gauge.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=0), paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#e6ebf5")
            st.plotly_chart(gauge, use_container_width=True)
            counts = pd.Series(risk.get("types", [])).value_counts()
            st.markdown("".join(f'<span class="pill">{ICON.get(t, "")} {t.replace("_", " ")} ×{n}</span>'
                                for t, n in counts.items()) or '<span class="muted">No alerts</span>',
                        unsafe_allow_html=True)
        with top[2]:
            st.markdown(f"**First seen** {lt(person.get('firstSeen'))}  \n**Last seen** {lt(person.get('lastSeen'))} "
                        f"at {names.get(person.get('lastCamera'), '-')}  \n**Cameras** "
                        f"{', '.join(names.get(c, c) for c in person.get('cameras', []))}")
            flagged = st.toggle("🚨 Watchlist", value=person.get("watchlist", False),
                                help="High-severity alert whenever this person re-appears on any camera")
            if flagged != person.get("watchlist", False):
                db.identities.update_one({"_id": gid}, {"$set": {"watchlist": flagged}})
                st.toast(f"Watchlist {'on' if flagged else 'off'} for {gid}")
            note = st.text_input("Analyst note (goes in the case file)", key=f"note-{gid}")
            st.download_button("📄 Download case file", build_case_html(db, gid, note), file_name=f"case-{gid}.html",
                               mime="text/html", use_container_width=True)
            if st.button("📂 Open a case", use_container_width=True):
                db.cases.insert_one({"title": f"Investigation {gid}", "status": "open", "subjects": [gid],
                                     "note": note, "site": person.get("site"), "createdAt": datetime.now(timezone.utc)})
                st.toast("Case opened")

        path = analytics.person_path(db, gid)
        snaps = {d["_id"]: d.get("snapshot") for d in db.tracklets.find({"globalId": gid}, {"snapshot": 1})}
        lcol, rcol = st.columns([1.3, 1])
        with lcol:
            st.subheader("Movement timeline & evidence")
            for i, s in enumerate(path, 1):
                how = f"matched · {s['matchScore']:.3f}" if s.get("matchScore") else "first sighting"
                st.markdown(f'<div class="step"><div class="n">{i}</div>{img_tag(snaps.get(s["_id"]))}<div>'
                            f'<b>{s["camName"]}</b><br>{lt(s["startTs"])} → {lt(s["endTs"])} · {s["dwellSec"]}s'
                            f'<br><span class="muted">{how}</span></div></div>', unsafe_allow_html=True)
        with rcol:
            st.subheader("Path on the site map")
            cams = pd.DataFrame([{"name": c["name"], "lng": c["location"]["coordinates"][0],
                                  "lat": c["location"]["coordinates"][1]}
                                 for c in db.cameras.find({"site": person.get("site")})])
            layers = [pdk.Layer("ScatterplotLayer", cams, get_position="[lng, lat]", get_radius=4,
                                get_fill_color=[56, 189, 248], pickable=True),
                      pdk.Layer("TextLayer", cams, get_position="[lng, lat]", get_text="name", get_size=13,
                                get_color=[230, 235, 245], get_pixel_offset=[0, -16])]
            if len(path) > 1:
                layers.append(pdk.Layer("PathLayer", [{"path": [p["coords"] for p in path]}], get_path="path",
                                        get_width=2, width_units="meters", get_color=[255, 77, 109]))
            if not cams.empty:
                st.pydeck_chart(pdk.Deck(layers=layers, map_provider="carto", map_style="dark",
                                         tooltip={"text": "{name}"},
                                         initial_view_state=pdk.ViewState(latitude=cams.lat.mean(),
                                                                          longitude=cams.lng.mean(), zoom=18.3)))
            st.subheader("Alerts")
            for a in db.alerts.find({"globalId": gid}).sort("ts", 1):
                alert_card(a, names, {}, key_prefix="person" if a.get("incidentId") or a.get("objectEventId") else None)


# ------------------------------------------------------------------------------------------------ THEFT & OBJECTS
with tabs[2]:
    names = cam_names()
    offenders = analytics.repeat_offenders(db, SITE)
    incs = analytics.incidents_with_suspects(db, SITE)
    events = list(db.object_events.find(site_filter()).sort("ts", 1))
    c = st.columns(4)
    kpi(c[0], "Reported thefts", len(incs), "dataset labels / EAS")
    kpi(c[1], "Repeat offenders", len(offenders), "present at ≥2 thefts")
    kpi(c[2], "Objects taken by others", sum(e.get("takenByOther", False) for e in events), "custody broken")
    kpi(c[3], "Unattended objects", sum(e["type"] == "unattended" for e in events), "left alone")
    st.write("")

    def show_incident(inc):
        seen = [s for s in inc["seen"] if s["_id"]]
        cols = st.columns([1.4, 3])
        if seen and seen[0].get("snapshot"):
            cols[0].image(bytes(seen[0]["snapshot"]), caption="evidence frame")
        thumb_css = "width:22px;height:44px;object-fit:cover;vertical-align:middle;border-radius:4px"
        cols[1].markdown(" ".join(
            f'<span class="pill">{img_tag(s.get("thumbnail"), thumb_css)} {s["_id"]}</span>'
            for s in seen) or "nobody matched",
            unsafe_allow_html=True)
        cols[1].caption(inc.get("source", ""))

    def incident_title(inc):
        n = sum(1 for s in inc["seen"] if s["_id"])
        return (f"{lt(inc['startTs'])}  ·  {names.get(inc['cameraId'], inc['cameraId'])}  ·  clip "
                f"{inc.get('clip')}  ·  {n} person(s) in view")

    def show_object_event(e):
        cols = st.columns([1.2, 3])
        if e.get("snapshot"):
            cols[0].image(bytes(e["snapshot"]))
        owner = db.tracklets.find_one({"cameraId": e["cameraId"], "localTrackId": e.get("ownerTrackId")},
                                      {"globalId": 1}) if e.get("ownerTrackId") is not None else None
        taker = db.tracklets.find_one({"cameraId": e["cameraId"], "localTrackId": e.get("takerTrackId")},
                                      {"globalId": 1}) if e.get("takerTrackId") is not None else None
        verdict = ("🔴 taken by someone else" if e.get("takenByOther") else
                   "🟡 left unattended" if e["type"] == "unattended" else "🟢 picked up by owner / unknown")
        cols[1].markdown(f"**{e['label'].title()}** at **{names.get(e['cameraId'], e['cameraId'])}** · {lt(e['ts'])}  \n"
                         f"{verdict}  \nowner: `{(owner or {}).get('globalId') or 'unknown'}` · "
                         f"taker: `{(taker or {}).get('globalId') or '-'}` · placed for {e.get('dwellSec', 0)}s")

    # Opened from the alert feed: show that exact theft / object event first, highlighted.
    focus = st.session_state.get("focus") or {}
    focus_inc = next((i for i in incs if i["_id"] == focus.get("incident")), None)
    focus_ev = next((e for e in events if e["_id"] == focus.get("object")), None)
    if focus.get("incident") or focus.get("object"):
        with st.container(key="focusbox"):
            top = st.columns([6, 1])
            top[0].markdown("#### 🎯 Opened from alert")
            if top[1].button("✖ Close", key="focus_close", use_container_width=True):
                st.session_state.pop("focus", None)
                st.rerun()
            if focus_inc:
                st.markdown(f"**🛍️ Reported theft** · {incident_title(focus_inc)}")
                show_incident(focus_inc)
            elif focus_ev:
                st.markdown("**🎒 Object event**")
                show_object_event(focus_ev)
            else:
                st.caption("That item isn't in the current site filter (pick 🌐 All sites in the sidebar).")
        st.write("")

    if offenders:
        st.subheader("🔁 Repeat offenders")
        thumbs = {p["_id"]: p.get("thumbnail") for p in db.identities.find({"_id": {"$in": [o["_id"] for o in offenders]}})}
        cols = st.columns(min(6, len(offenders)))
        for col, o in zip(cols, offenders[:6]):
            col.markdown(f'<div class="poi">{img_tag(thumbs.get(o["_id"]))}<div class="g">{o["_id"]}</div>'
                         f'<div class="muted">{o["n"]} thefts · {lt(o["first"])}–{lt(o["last"])}</div></div>',
                         unsafe_allow_html=True)
    st.subheader("🛍️ Reported thefts and who was there")
    if not incs:
        st.caption("No incidents for this site.")
    for inc in incs:
        is_focus = inc is focus_inc
        with st.expander(("🎯 " if is_focus else "") + incident_title(inc), expanded=is_focus):
            show_incident(inc)
    st.subheader("🎒 Object custody")
    if not events:
        st.caption("No object events for this site.")
    for e in events:
        show_object_event(e)


# ------------------------------------------------------------------------------------------------ SEARCH
with tabs[3]:
    st.write("Find every camera visit of a person. Upload a photo (the Re-ID model embeds it) **or** pick a stored "
             "sighting; `$vectorSearch` then returns the closest visits, grouped by identity.")

    @st.cache_resource
    def load_models():
        from ultralytics import YOLO

        from reid import ReIDExtractor
        return YOLO(os.path.join(config.ROOT, config.YOLO_MODEL)), ReIDExtractor(device=config.DEVICE)

    mode = st.segmented_control("Query", ["Pick a sighting", "Upload a photo"], default="Pick a sighting")
    query, model_name = None, None
    if mode == "Upload a photo":
        upload = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])
        if upload:
            img = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
            detector, reid = load_models()
            boxes = detector(img, classes=[0], verbose=False)[0].boxes.xyxy.cpu().numpy()
            if len(boxes):
                areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                box = boxes[int(np.argmax(areas))]
            else:
                box = np.array([0, 0, img.shape[1], img.shape[0]], dtype=np.float32)
            x1, y1, x2, y2 = box.astype(int)
            st.image(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB), caption="query person", width=120)
            query, model_name = to_bson_vector(reid(img, box[None, :])[0]), reid.name
    else:
        sample = list(db.tracklets.find({"globalId": {"$ne": None}, **site_filter()},
                                        {"thumbnail": 1, "globalId": 1, "cameraId": 1, "embedding": 1, "reidModel": 1,
                                         "numEmbeddings": 1}).sort("numEmbeddings", -1).limit(16))
        if sample:
            cols = st.columns(len(sample))
            for i, (col, s) in enumerate(zip(cols, sample)):
                if s.get("thumbnail"):
                    col.image(bytes(s["thumbnail"]), use_container_width=True)
                col.caption(s["globalId"])
            pick = st.select_slider("Sighting", options=list(range(len(sample))),
                                    format_func=lambda i: f"{sample[i]['globalId']} @ {sample[i]['cameraId']}")
            query, model_name = sample[pick]["embedding"], sample[pick]["reidModel"]
    if query is not None:
        pipeline = [
            {"$vectorSearch": {"index": config.VECTOR_INDEX, "path": "embedding", "queryVector": query,
                               "numCandidates": 400, "limit": 40,
                               "filter": {"reidModel": {"$eq": model_name}, **({"site": {"$eq": SITE}} if SITE else {})}}},
            {"$project": {"cameraId": 1, "startTs": 1, "globalId": 1, "thumbnail": 1,
                          "score": {"$meta": "vectorSearchScore"}}},
            {"$sort": {"score": -1}},
            {"$group": {"_id": "$globalId", "best": {"$max": "$score"}, "visits": {"$push": "$$ROOT"}}},
            {"$sort": {"best": -1}},
            {"$limit": 6},
        ]
        hits = list(db.tracklets.aggregate(pipeline))
        if not hits:
            st.warning("No matches.")
        for h in hits:
            st.markdown(f"**{h['_id'] or 'unassigned'}** · best similarity **{h['best']:.3f}**")
            cols = st.columns(10)
            for col, v in zip(cols, h["visits"][:10]):
                if v.get("thumbnail"):
                    col.image(bytes(v["thumbnail"]), caption=f"{v['cameraId']} {lt(v['startTs'], '%H:%M:%S')} "
                                                             f"· {v['score']:.2f}")


# ------------------------------------------------------------------------------------------------ ANALYTICS
with tabs[4]:
    names = cam_names()
    cam_list = [c for c in config.CAMERAS if not SITE or c.get("site") == SITE]
    st.subheader("Where people walk (heatmaps from trajectories, binned by an aggregation pipeline)")
    hcols = st.columns(min(4, len(cam_list)) or 1)
    for i, cam in enumerate(cam_list):
        grid = np.array(analytics.heatmap(db, cam["_id"], bins=32), dtype=np.float32)
        bg = camera_background(cam["_id"])
        if bg is None or grid.max() == 0:
            continue
        heat = cv2.resize(cv2.GaussianBlur(grid / grid.max(), (0, 0), 1.2), (bg.shape[1], bg.shape[0]))
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        mix = np.where(heat[..., None] > 0.05, cv2.addWeighted(bg, 0.45, color, 0.75, 0), (bg * 0.6).astype(np.uint8))
        hcols[i % len(hcols)].image(cv2.cvtColor(mix, cv2.COLOR_BGR2RGB), caption=cam["name"], use_container_width=True)

    left, right = st.columns(2)
    occ = pd.DataFrame(analytics.occupancy_series(db, minutes=24 * 60, bin_seconds=10,
                                                   cameras=[c["_id"] for c in cam_list]))
    with left:
        st.subheader("People in view (time-series collection)")
        if not occ.empty:
            fig = go.Figure()
            for cam_id, g in occ.groupby("cameraId"):
                fig.add_trace(go.Scatter(x=g["bucket"], y=g["avg"], mode="lines", name=names.get(cam_id, cam_id),
                                         line=dict(width=2, shape="spline")))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", font_color="#e6ebf5", legend=dict(orientation="h"))
            st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Camera graph (learned hand-overs)")
        cams_df = {c["_id"]: c for c in db.cameras.find(site_filter())}
        routes = analytics.top_routes(db, limit=50, site=SITE)
        fig = go.Figure()
        maxc = max([r["count"] for r in routes] or [1])
        for r in routes:
            a, b = cams_df.get(r["from"]), cams_df.get(r["to"])
            if not a or not b or r["from"] == r["to"]:
                continue
            (x0, y0), (x1, y1) = a["location"]["coordinates"], b["location"]["coordinates"]
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="text",
                                     text=f"{a['name']} → {b['name']}: {r['count']} (avg {r['avgGapSec']}s)",
                                     line=dict(width=1 + 7 * r["count"] / maxc, color="rgba(56,189,248,.55)"),
                                     showlegend=False))
        fig.add_trace(go.Scatter(x=[c["location"]["coordinates"][0] for c in cams_df.values()],
                                 y=[c["location"]["coordinates"][1] for c in cams_df.values()],
                                 mode="markers+text", text=[c["name"] for c in cams_df.values()],
                                 textposition="top center", marker=dict(size=16, color="#ff4d6d"), showlegend=False))
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font_color="#e6ebf5", xaxis_visible=False, yaxis_visible=False)
        st.plotly_chart(fig, use_container_width=True)

    l2, r2 = st.columns(2)
    with l2:
        st.subheader("Alerts by type")
        by_type = list(db.alerts.aggregate([{"$match": site_filter()}, {"$group": {"_id": "$type", "n": {"$sum": 1}}},
                                            {"$sort": {"n": -1}}]))
        if by_type:
            fig = go.Figure(go.Bar(x=[r["n"] for r in by_type], y=[r["_id"].replace("_", " ") for r in by_type],
                                   orientation="h", marker_color="#38bdf8"))
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", font_color="#e6ebf5", yaxis_autorange="reversed")
            st.plotly_chart(fig, use_container_width=True)
    with r2:
        st.subheader("Learned transit times")
        links = [{"from": names.get(l["_id"]["from"], l["_id"]["from"]), "to": names.get(l["_id"]["to"], l["_id"]["to"]),
                  "mean gap (s)": round(l["meanGap"], 1), "σ (s)": round(l.get("stdGap") or 0, 1),
                  "samples": l["count"], "trusted": l["count"] >= config.MIN_LINK_SAMPLES}
                 for l in db.camera_links.find() if not SITE or config.CAMERA_BY_ID.get(l["_id"]["to"], {}).get("site") == SITE]
        st.dataframe(pd.DataFrame(links), use_container_width=True, hide_index=True)
    st.subheader("Sites at a glance ($facet)")
    summ = analytics.site_summary(db)
    st.dataframe(pd.DataFrame([{"site": config.SITES.get(k, {}).get("name", k), **v} for k, v in summ.items() if k]),
                 use_container_width=True, hide_index=True)


# ------------------------------------------------------------------------------------------------ HOW IT WORKS
with tabs[5]:
    st.markdown("""
### The pipeline
1. **ingest.py** — YOLOv8 finds people *and* bags/laptops/phones, BoT-SORT tracks them inside one camera, OSNet turns
   each person-visit into a **512-d appearance vector** (stored as compact float32 BSON). Object custody logic watches
   who leaves an object and who takes it.
2. **matcher.py** — a **change stream** fires on every new visit. `$geoNear` finds nearby cameras, `camera_links` gives
   learned transit times, and **`$vectorSearch` with pre-filters** (camera + time window) finds the most similar
   earlier visits. Appearance decides, space-time vetoes. A **multi-document transaction** assigns the global ID.
3. **alerts.py** — a second change stream turns visits, identities and object events into alerts: theft presence,
   object taken, unattended object, watchlist, revisits, after-hours, loitering. A unique index makes each fire once.
4. **render.py** — replays the logged boxes with the IDs MongoDB assigned → the video wall.
5. **dashboard.py** — risk board, case files, heatmaps and charts are aggregation pipelines (`$facet`, `$lookup`
   with correlated sub-pipelines, `$unwind` + `$group` binning, `$switch` scoring).
""")
    st.subheader("The live query the matcher runs")
    st.code("""{"$vectorSearch": {
   "index": "tracklet_vector_index", "path": "embedding", "queryVector": <512 floats>,
   "numCandidates": 200, "limit": 15,
   "filter": {"$and": [{"reidModel": {"$eq": "osnet_x0_25_msmt17"}},
                       {"$or": [ {cameraId: "terrace-c1", endTs: {$gte: t-120s, $lte: t+600s}},   // overlapping view
                                 {cameraId: "terrace-c0", endTs: {$gte: t-120s, $lte: t+2s}} ]}]}   // same camera
}}""", language="javascript")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Collections")
        st.dataframe(pd.DataFrame([{"collection": n, "documents": db[n].estimated_document_count()}
                                   for n in sorted(db.list_collection_names()) if not n.startswith("system.")]),
                     hide_index=True, use_container_width=True)
    with c2:
        st.subheader("Indexes on tracklets")
        rows = [{"name": i["name"], "key": str(dict(i["key"])), "ttl": i.get("expireAfterSeconds", "")}
                for i in db.tracklets.list_indexes()]
        try:
            rows += [{"name": i["name"], "key": "vectorSearch (512-d cosine + filters)", "ttl": ""}
                     for i in db.tracklets.list_search_indexes()]
        except Exception:  # noqa: BLE001 - search indexes not available on plain mongod
            pass
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.subheader("Footage & credits")
    for k, s in config.SITES.items():
        st.markdown(f"- **{s['name']}** — {s['credit']}")
    st.caption("Identities are investigative leads produced by appearance similarity, not proof of identity. "
               "No face recognition. Raw sightings expire automatically (TTL).")
