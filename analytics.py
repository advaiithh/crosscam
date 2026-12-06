"""Aggregation pipelines used by the matcher and the dashboard."""
from datetime import datetime, timedelta, timezone

import config


def learn_camera_links(db):
    """Self-learning camera graph: average transit time between every camera pair,
    computed from confident matches and upserted into camera_links with $merge."""
    db.transitions.aggregate([
        {"$match": {"fused": {"$gte": config.LINK_LEARN_MIN_SCORE}}},
        {"$group": {
            "_id": {"from": "$fromCam", "to": "$toCam"},
            "meanGap": {"$avg": "$gapSec"},
            "stdGap": {"$stdDevSamp": "$gapSec"},
            "count": {"$sum": 1},
            "updatedAt": {"$max": "$createdAt"},
        }},
        {"$merge": {"into": "camera_links", "on": "_id", "whenMatched": "replace", "whenNotMatched": "insert"}},
    ])


def person_path(db, global_id):
    """Every camera visit of one person in time order, joined with camera info."""
    return list(db.tracklets.aggregate([
        {"$match": {"globalId": global_id}},
        {"$sort": {"startTs": 1}},
        {"$lookup": {"from": "cameras", "localField": "cameraId", "foreignField": "_id", "as": "cam"}},
        {"$unwind": "$cam"},
        {"$project": {
            "cameraId": 1, "startTs": 1, "endTs": 1, "thumbnail": 1, "matchScore": 1,
            "camName": "$cam.name", "coords": "$cam.location.coordinates",
            "dwellSec": {"$dateDiff": {"startDate": "$startTs", "endDate": "$endTs", "unit": "second"}},
        }},
    ]))


def unique_visitors(db, hours=24, bin_minutes=60, site=None):
    """Distinct people per camera per time bucket (from identities, not raw detections)."""
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    return list(db.tracklets.aggregate([
        {"$match": {"startTs": {"$gte": since}, "globalId": {"$ne": None}, **_site_match(site)}},
        {"$group": {
            "_id": {"cam": "$cameraId",
                    "bucket": {"$dateTrunc": {"date": "$startTs", "unit": "minute", "binSize": bin_minutes}}},
            "people": {"$addToSet": "$globalId"},
            "avgDwell": {"$avg": "$dwellSec"},
        }},
        {"$project": {"_id": 0, "cameraId": "$_id.cam", "bucket": "$_id.bucket",
                      "visitors": {"$size": "$people"}, "avgDwell": {"$round": ["$avgDwell", 1]}}},
        {"$sort": {"bucket": 1}},
    ]))


def occupancy_series(db, minutes=60, bin_seconds=30, cameras=None):
    """Average / peak people in frame per camera from the time-series collection."""
    since = datetime.now(timezone.utc) - timedelta(minutes=minutes)
    match = {"ts": {"$gte": since}}
    if cameras:
        match["cameraId"] = {"$in": list(cameras)}
    return list(db.occupancy.aggregate([
        {"$match": match},
        {"$group": {
            "_id": {"cam": "$cameraId",
                    "bucket": {"$dateTrunc": {"date": "$ts", "unit": "second", "binSize": bin_seconds}}},
            "avg": {"$avg": "$count"}, "peak": {"$max": "$count"},
        }},
        {"$project": {"_id": 0, "cameraId": "$_id.cam", "bucket": "$_id.bucket",
                      "avg": {"$round": ["$avg", 2]}, "peak": 1}},
        {"$sort": {"bucket": 1}},
    ]))


def top_routes(db, limit=10, site=None):
    """Most common camera-to-camera movements."""
    return list(db.transitions.aggregate([
        {"$match": {"fromCam": {"$ne": None}, **_site_match(site)}},
        {"$group": {"_id": {"from": "$fromCam", "to": "$toCam"}, "count": {"$sum": 1},
                    "avgGap": {"$avg": "$gapSec"}}},
        {"$sort": {"count": -1}},
        {"$limit": limit},
        {"$project": {"_id": 0, "from": "$_id.from", "to": "$_id.to", "count": 1,
                      "avgGapSec": {"$round": ["$avgGap", 1]}}},
    ]))


# ---------------------------------------------------------------------------------------------- theft & risk
def _site_match(site, field="site"):
    return {field: site} if site else {}


def risk_board(db, site=None, limit=20):
    """Persons of interest: every alert linked to a person adds RISK_WEIGHTS[type] points (capped at 100).
    Repeated incidents add up, so a repeat offender rises to the top."""
    weight = {"$switch": {"branches": [{"case": {"$eq": ["$type", t]}, "then": w}
                                       for t, w in config.RISK_WEIGHTS.items()], "default": 0}}
    return list(db.alerts.aggregate([
        {"$match": {"globalId": {"$ne": None}, **_site_match(site)}},
        {"$group": {"_id": "$globalId", "points": {"$sum": weight}, "alerts": {"$sum": 1},
                    "types": {"$push": "$type"}, "lastAlert": {"$max": "$ts"}}},
        {"$set": {"risk": {"$min": [100, "$points"]}}},
        {"$sort": {"risk": -1, "alerts": -1}},
        {"$limit": limit},
        {"$lookup": {"from": "identities", "localField": "_id", "foreignField": "_id", "as": "person",
                     "pipeline": [{"$project": {"thumbnail": 1, "cameras": 1, "numTracklets": 1,
                                                "firstSeen": 1, "lastSeen": 1, "watchlist": 1, "site": 1}}]}},
        {"$unwind": "$person"},
    ]))


def risk_of(db, gid):
    rows = [r for r in risk_board(db, limit=1000) if r["_id"] == gid]
    return rows[0] if rows else {"risk": 0, "alerts": 0, "types": []}


def repeat_offenders(db, site=None, min_incidents=2):
    """People present at two or more separate reported thefts."""
    return list(db.alerts.aggregate([
        {"$match": {"type": "theft_incident", "globalId": {"$ne": None}, **_site_match(site)}},
        {"$group": {"_id": "$globalId", "incidents": {"$addToSet": "$incidentId"}, "first": {"$min": "$ts"},
                    "last": {"$max": "$ts"}}},
        {"$set": {"n": {"$size": "$incidents"}}},
        {"$match": {"n": {"$gte": min_incidents}}},
        {"$sort": {"n": -1}},
    ]))


def incidents_with_suspects(db, site=None):
    """Each reported theft with the people the system saw during it ($lookup with a correlated pipeline)."""
    return list(db.incidents.aggregate([
        {"$match": _site_match(site)},
        {"$sort": {"startTs": 1}},
        {"$lookup": {"from": "tracklets", "let": {"cam": "$cameraId", "s": "$startTs", "e": "$endTs"}, "as": "seen",
                     "pipeline": [
                         {"$match": {"$expr": {"$and": [{"$eq": ["$cameraId", "$$cam"]},
                                                        {"$lt": ["$startTs", "$$e"]},
                                                        {"$gt": ["$endTs", "$$s"]}]}}},
                         {"$group": {"_id": "$globalId", "thumbnail": {"$first": "$thumbnail"},
                                     "snapshot": {"$first": "$snapshot"}}}]}},
    ]))


def heatmap(db, camera_id, bins=24):
    """Where people walk on one camera: trajectory points binned on a grid, entirely in the database."""
    rows = db.tracklets.aggregate([
        {"$match": {"cameraId": camera_id}},
        {"$unwind": "$trajectory"},
        {"$group": {"_id": {
            "x": {"$min": [bins - 1, {"$floor": {"$multiply": [{"$arrayElemAt": ["$trajectory", 0]}, bins]}}]},
            "y": {"$min": [bins - 1, {"$floor": {"$multiply": [{"$arrayElemAt": ["$trajectory", 1]}, bins]}}]}},
            "n": {"$sum": 1}}},
    ])
    grid = [[0] * bins for _ in range(bins)]
    for r in rows:
        x, y = int(r["_id"]["x"]), int(r["_id"]["y"])
        if 0 <= x < bins and 0 <= y < bins:
            grid[y][x] = r["n"]
    return grid


def site_summary(db):
    """Headline numbers per site in one round trip ($facet)."""
    out = list(db.tracklets.aggregate([
        {"$facet": {
            "visits": [{"$group": {"_id": "$site", "n": {"$sum": 1}}}],
            "people": [{"$match": {"globalId": {"$ne": None}}},
                       {"$group": {"_id": {"site": "$site", "g": "$globalId"}}},
                       {"$group": {"_id": "$_id.site", "n": {"$sum": 1}}}],
        }}]))[0]
    res = {}
    for key in ("visits", "people"):
        for r in out[key]:
            res.setdefault(r["_id"], {})[key] = r["n"]
    for r in db.alerts.aggregate([{"$group": {"_id": "$site", "n": {"$sum": 1}}}]):
        res.setdefault(r["_id"], {})["alerts"] = r["n"]
    for r in db.transitions.aggregate([{"$group": {"_id": "$site", "n": {"$sum": 1}}}]):
        res.setdefault(r["_id"], {})["links"] = r["n"]
    return res
