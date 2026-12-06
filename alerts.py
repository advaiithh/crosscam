"""Real-time alert engine driven by change streams.

  after_hours       someone appears on a camera outside its allowed hours
  loitering         someone stays in one camera view longer than the camera's loiter limit
  watchlist         a person flagged in the dashboard re-appears on ANY camera
  revisit           the same person comes back to one camera REVISIT_MIN times ("casing" a place)
  unattended_object a bag / laptop / phone has been left with nobody near it
  object_taken      a placed object was picked up by someone other than the person who left it
  theft_incident    a person was in view during a reported theft (store incidents: dataset labels)

Object alerts name a camera-local track; once matcher.py gives that track a global person ID the alert
is linked to the person, so it counts towards their risk score.

    python alerts.py          # catch up on everything stored so far, then watch live
    python alerts.py --once   # catch up and exit (used by run_demo.py)
"""
import argparse
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from pymongo.errors import DuplicateKeyError

import config
from db import get_db

TZ = ZoneInfo(config.LOCAL_TZ)
REVISIT_GAP_SEC = 10  # visits closer than this are one visit split by the tracker


def raise_alert(db, key, kind, severity, message, *, camera_id, ts, global_id=None, subject=None, extra=None):
    try:
        db.alerts.insert_one({
            "type": kind, "severity": severity, "cameraId": camera_id, "trackletId": key,
            "site": config.CAMERA_BY_ID.get(camera_id, {}).get("site"),
            "globalId": global_id, "subject": subject, "message": message, "ts": ts,
            "acknowledged": False, "createdAt": datetime.now(timezone.utc), **(extra or {}),
        })
        print(f"ALERT [{severity}] {message}")
    except DuplicateKeyError:
        pass  # unique (trackletId, type) index -> each alert fires once, even after a restart


def cam_name(db, cam_id):
    return (db.cameras.find_one({"_id": cam_id}, {"name": 1}) or {}).get("name", cam_id)


def on_new_tracklet(db, t):
    cam = db.cameras.find_one({"_id": t["cameraId"]}) or {}
    name = cam.get("name", t["cameraId"])
    hours = cam.get("allowedHours")
    local = t["startTs"].astimezone(TZ)
    if hours and not (hours[0] <= local.hour < hours[1]):
        raise_alert(db, t["_id"], "after_hours", "high",
                    f"Person on {name} at {local:%H:%M} (allowed {hours[0]}:00-{hours[1]}:00)",
                    camera_id=t["cameraId"], ts=t["startTs"], global_id=t.get("globalId"))
    limit = cam.get("loiterSec", config.LOITER_SEC)
    dwell = (t["endTs"] - t["startTs"]).total_seconds()
    if limit and dwell >= limit:
        raise_alert(db, t["_id"], "loitering", "medium", f"Person stayed {dwell:.0f}s at {name}",
                    camera_id=t["cameraId"], ts=t["startTs"], global_id=t.get("globalId"))


def count_visits(visits, gap_sec=REVISIT_GAP_SEC):
    """visits: [(startTs, endTs)] sorted by start. Tracker splits shorter than gap_sec are merged."""
    n, last_end = 0, None
    for start, end in visits:
        if last_end is None or (start - last_end).total_seconds() >= gap_sec:
            n += 1
        last_end = end if last_end is None else max(last_end, end)
    return n


def on_identity_assigned(db, t):
    gid, cam_id = t["globalId"], t["cameraId"]
    # link alerts already raised on this visit / this local track to the person
    db.alerts.update_many({"trackletId": t["_id"], "globalId": None}, {"$set": {"globalId": gid}})
    db.alerts.update_many({"subject.cameraId": cam_id, "subject.localTrackId": t["localTrackId"],
                           "globalId": None}, {"$set": {"globalId": gid}})
    if db.identities.find_one({"_id": gid, "watchlist": True}, {"_id": 1}):
        raise_alert(db, t["_id"], "watchlist", "high", f"Watchlisted {gid} seen at {cam_name(db, cam_id)}",
                    camera_id=cam_id, ts=t["startTs"], global_id=gid)
    # present during a reported theft on this camera?
    for inc in db.incidents.find({"cameraId": cam_id, "startTs": {"$lt": t["endTs"]}, "endTs": {"$gt": t["startTs"]}}):
        raise_alert(db, f"{inc['_id']}:{gid}", "theft_incident", "high",
                    f"{gid} was at {cam_name(db, cam_id)} during reported shoplifting (clip {inc.get('clip', '?')})",
                    camera_id=cam_id, ts=inc["startTs"], global_id=gid, extra={"incidentId": inc["_id"]})
    visits = [(v["startTs"], v["endTs"]) for v in
              db.tracklets.find({"globalId": gid, "cameraId": cam_id}, {"startTs": 1, "endTs": 1}).sort("startTs", 1)]
    n = count_visits(visits)
    if n >= config.REVISIT_MIN:
        raise_alert(db, f"{gid}:{cam_id}", "revisit", "medium",
                    f"{gid} came back to {cam_name(db, cam_id)} {n} times (casing?)",
                    camera_id=cam_id, ts=t["startTs"], global_id=gid, extra={"visits": n})


def owner_or_taker_gid(db, cam_id, track_id):
    if track_id is None:
        return None
    doc = db.tracklets.find_one({"cameraId": cam_id, "localTrackId": track_id, "globalId": {"$ne": None}},
                                {"globalId": 1})
    return doc["globalId"] if doc else None


def on_object_event(db, ev):
    cam_id, name = ev["cameraId"], cam_name(db, ev["cameraId"])
    if ev["type"] == "unattended":
        owner = owner_or_taker_gid(db, cam_id, ev.get("ownerTrackId"))
        who = f" left by {owner}" if owner else (" (owner unknown)" if ev.get("ownerTrackId") is None
                                                 else f" left by track {ev['ownerTrackId']}")
        raise_alert(db, ev["_id"], "unattended_object", "medium", f"Unattended {ev['label']} at {name}{who}",
                    camera_id=cam_id, ts=ev["ts"], global_id=owner,
                    subject={"cameraId": cam_id, "localTrackId": ev.get("ownerTrackId")}
                    if ev.get("ownerTrackId") is not None else None,
                    extra={"objectEventId": ev["_id"]})
    elif ev["type"] == "removed" and ev.get("takerTrackId") is not None:
        taker = owner_or_taker_gid(db, cam_id, ev["takerTrackId"])
        owner = owner_or_taker_gid(db, cam_id, ev.get("ownerTrackId"))
        if not ev.get("takenByOther") or (taker and owner and taker == owner):
            return  # the owner picked up their own bag
        who = taker or f"track {ev['takerTrackId']}"
        whose = f"{owner}'s" if owner else "an unattended"
        raise_alert(db, ev["_id"], "object_taken", "high", f"{who} picked up {whose} {ev['label']} at {name}",
                    camera_id=cam_id, ts=ev["ts"], global_id=taker,
                    subject={"cameraId": cam_id, "localTrackId": ev["takerTrackId"]},
                    extra={"objectEventId": ev["_id"], "ownerGlobalId": owner})


def catch_up(db):
    """Process everything already stored. Idempotent thanks to the unique alert index."""
    n = 0
    for t in db.tracklets.find({}, {"embedding": 0, "thumbnail": 0, "snapshot": 0}).sort("startTs", 1):
        on_new_tracklet(db, t)
        if t.get("globalId"):
            on_identity_assigned(db, t)
        n += 1
    for ev in db.object_events.find({}, {"snapshot": 0}).sort("ts", 1):
        on_object_event(db, ev)
        n += 1
    return n


def main(once=False):
    db = get_db()
    track_pipeline = [{"$match": {"$or": [
        {"operationType": "insert"},
        {"operationType": "update", "updateDescription.updatedFields.globalId": {"$exists": True}},
    ]}}]
    with db.tracklets.watch(track_pipeline, full_document="updateLookup") as tstream, \
            db.object_events.watch([{"$match": {"operationType": "insert"}}]) as ostream:
        # streams are opened first, then the backlog is processed -> nothing slips through in between
        print(f"caught up on {catch_up(db)} stored events")
        if once:
            return
        print("alert engine watching tracklets and object events...")
        while True:
            idle = True
            for stream, kind in ((tstream, "t"), (ostream, "o")):
                change = stream.try_next()
                if change is None:
                    continue
                idle = False
                doc = change.get("fullDocument")
                if not doc:
                    continue
                if kind == "o":
                    on_object_event(db, doc)
                elif change["operationType"] == "insert":
                    on_new_tracklet(db, doc)
                elif doc.get("globalId"):
                    on_identity_assigned(db, doc)
            if idle:
                time.sleep(0.2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="process stored events and exit")
    try:
        main(ap.parse_args().once)
    except KeyboardInterrupt:
        print("stopped")
