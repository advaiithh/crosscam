"""Cross-camera identity matcher - MongoDB is the association engine.

For every new tracklet (delivered instantly by a change stream):
  1. $geoNear          -> which cameras are physically close enough to hand a person over
  2. camera_links      -> learned transit time per camera pair -> per-camera time windows
  3. $vectorSearch     -> nearest Re-ID embeddings, pre-filtered by camera AND time window
  4. scoring           -> appearance decides, space-time vetoes and ranks
  5. transaction       -> assign global person ID + update identity + log transition atomically

    python matcher.py
"""
from datetime import datetime, timedelta, timezone

from pymongo import ReturnDocument
from pymongo.errors import OperationFailure, PyMongoError

import config
import scoring
from analytics import learn_camera_links
from db import get_client, get_db

RESUME_KEY = "matcher_resume_token"


def neighbour_cameras(db, camera):
    return list(db.cameras.aggregate([
        {"$geoNear": {"near": camera["location"], "distanceField": "distM",
                      "maxDistance": config.NEIGHBOUR_RADIUS_M, "spherical": True}},
        {"$project": {"_id": 1, "distM": 1}},
    ]))


def busy_identities(db, t, global_ids, tolerance_sec=1.0):
    """Identities that already have a visit on t's camera overlapping t in time (physically impossible
    to also be t). Uses the {globalId, startTs} index."""
    if not global_ids:
        return set()
    tol = timedelta(seconds=tolerance_sec)
    return set(db.tracklets.distinct("globalId", {
        "globalId": {"$in": list(global_ids)}, "cameraId": t["cameraId"], "_id": {"$ne": t["_id"]},
        "startTs": {"$lt": t["endTs"] - tol}, "endTs": {"$gt": t["startTs"] + tol},
    }))


def find_candidates(db, t):
    camera = db.cameras.find_one({"_id": t["cameraId"]})
    if camera is None:
        print(f"  unknown camera {t['cameraId']} - run setup_db.py")
        return []
    neighbours = neighbour_cameras(db, camera)  # includes the same camera (re-entry)
    links = {l["_id"]["from"]: l for l in db.camera_links.find({"_id.to": t["cameraId"]})}

    # One time window per neighbouring camera, tightened once the link is learned.
    # Cameras of one site that watch the same area (overlapping views) can see a person at the SAME
    # time, so their window reaches forward by the site's overlap. The same camera never can: one
    # person is never two simultaneous tracks in one view.
    per_camera = []
    for nb in neighbours:
        overlap = config.camera_overlap_sec(t["cameraId"], nb["_id"])
        lo, hi = scoring.candidate_window(
            t["startTs"], links.get(nb["_id"]), max_gap=config.MAX_GAP_SEC, overlap=overlap,
            min_samples=config.MIN_LINK_SAMPLES, min_std=config.MIN_STD_SEC)
        per_camera.append({"$and": [{"cameraId": {"$eq": nb["_id"]}},
                                    {"endTs": {"$gte": lo}}, {"endTs": {"$lte": hi}}]})
    if not per_camera:
        return []

    pipeline = [
        {"$vectorSearch": {
            "index": config.VECTOR_INDEX,
            "path": "embedding",
            "queryVector": t["embedding"],
            "numCandidates": config.NUM_CANDIDATES,
            "limit": config.LIMIT,
            # Only tracklets that had already started: later ones have no identity yet, and with overlapping
            # views (long forward window) they would fill the whole LIMIT and crowd out the real match.
            "filter": {"$and": [{"reidModel": {"$eq": t["reidModel"]}}, {"startTs": {"$lte": t["startTs"]}},
                                {"$or": per_camera}]},
        }},
        {"$match": {"_id": {"$ne": t["_id"]}, "globalId": {"$ne": None}}},
        {"$project": {"cameraId": 1, "endTs": 1, "globalId": 1, "score": {"$meta": "vectorSearchScore"}}},
    ]
    raw = list(db.tracklets.aggregate(pipeline))
    busy = busy_identities(db, t, {c["globalId"] for c in raw})
    scored = []
    for c in raw:
        if c["globalId"] in busy:
            continue  # that person is already in this camera view during this visit -> cannot be t
        gap = (t["startTs"] - c["endTs"]).total_seconds()
        ts_score = scoring.time_likelihood(gap, links.get(c["cameraId"]), max_gap=config.MAX_GAP_SEC,
                                           min_samples=config.MIN_LINK_SAMPLES, min_std=config.MIN_STD_SEC)
        scored.append({**c, "gapSec": gap, "appScore": c["score"], "timeScore": ts_score,
                       "fused": scoring.fuse(c["score"], ts_score, config.W_APPEARANCE)})
    return scored


def next_global_id(db, session):
    doc = db.counters.find_one_and_update({"_id": "person"}, {"$inc": {"seq": 1}}, upsert=True,
                                          return_document=ReturnDocument.AFTER, session=session)
    return f"P-{doc['seq']:04d}"


def assign(client, db, t, best):
    now = datetime.now(timezone.utc)

    def txn(s):
        gid = best["globalId"] if best else next_global_id(db, s)
        res = db.tracklets.update_one(
            {"_id": t["_id"], "globalId": None},
            {"$set": {"globalId": gid, "matchScore": round(best["fused"], 4) if best else None,
                      "matchedFrom": best["_id"] if best else None}}, session=s)
        if res.modified_count == 0:
            return None  # someone already processed it -> idempotent
        db.identities.update_one({"_id": gid}, {
            "$setOnInsert": {"firstSeen": t["startTs"], "thumbnail": t.get("thumbnail"), "watchlist": False,
                             "site": t.get("site")},
            "$max": {"lastSeen": t["endTs"]},
            "$set": {"lastCamera": t["cameraId"]},
            "$inc": {"numTracklets": 1},
            "$addToSet": {"cameras": t["cameraId"]},
            "$push": {"recentPath": {"$each": [{"cameraId": t["cameraId"], "ts": t["startTs"]}],
                                     "$slice": -50}},  # bounded array pattern
        }, upsert=True, session=s)
        if best:
            db.transitions.insert_one({
                "globalId": gid, "fromCam": best["cameraId"], "toCam": t["cameraId"], "site": t.get("site"),
                "fromTracklet": best["_id"], "toTracklet": t["_id"],
                "gapSec": round(best["gapSec"], 2), "appScore": round(best["appScore"], 4),
                "timeScore": round(best["timeScore"], 4), "fused": round(best["fused"], 4), "createdAt": now,
            }, session=s)
        return gid

    with client.start_session() as session:
        return session.with_transaction(txn)


class Matcher:
    def __init__(self):
        self.client = get_client()
        self.db = get_db()
        self.matches_since_learn = 0

    def handle(self, t):
        if t.get("globalId"):
            return
        threshold = config.APP_THRESHOLDS.get(t["reidModel"], config.DEFAULT_APP_THRESHOLD)
        try:
            candidates = find_candidates(self.db, t)
        except OperationFailure as exc:
            print(f"  $vectorSearch failed ({exc.details.get('errmsg', exc)}). Is the vector index READY?")
            raise
        best = scoring.choose_best(candidates, app_threshold=threshold,
                                   min_time_likelihood=config.MIN_TIME_LIKELIHOOD)
        gid = assign(self.client, self.db, t, best)
        if gid is None:
            return
        if best:
            print(f"MATCH  {t['cameraId']} track {t['localTrackId']} -> {gid}  (from {best['cameraId']}, "
                  f"app={best['appScore']:.3f} time={best['timeScore']:.2f} gap={best['gapSec']:.0f}s)")
            self.matches_since_learn += 1
            if self.matches_since_learn >= config.RELEARN_EVERY:
                learn_camera_links(self.db)
                self.matches_since_learn = 0
                print("  camera links re-learned")
        else:
            top = max((c["appScore"] for c in candidates), default=None)
            hint = f" (best app score {top:.3f} < {threshold})" if top is not None else ""
            print(f"NEW    {t['cameraId']} track {t['localTrackId']} -> {gid}{hint}")

    def save_token(self, token):
        self.db.meta.update_one({"_id": RESUME_KEY}, {"$set": {"token": token}}, upsert=True)

    def run(self, once=False):
        doc = self.db.meta.find_one({"_id": RESUME_KEY})
        token = doc["token"] if doc else None
        pipeline = [{"$match": {"operationType": "insert"}}]
        try:
            stream = self.db.tracklets.watch(pipeline, resume_after=token)
        except OperationFailure:
            print("resume token expired - starting fresh")
            stream = self.db.tracklets.watch(pipeline)
        with stream:
            # Stream is opened FIRST, then the backlog is processed, so nothing inserted in between is lost.
            backlog = list(self.db.tracklets.find({"globalId": None}).sort("startTs", 1))
            if backlog:
                print(f"processing backlog of {len(backlog)} tracklets in time order...")
            for t in backlog:
                self.handle(t)
            learn_camera_links(self.db)
            if once:
                print(f"done: {self.db.identities.count_documents({})} people, "
                      f"{self.db.transitions.count_documents({})} cross-camera links")
                return
            print("watching for new tracklets (Ctrl+C to stop)...")
            for change in stream:
                self.handle(change["fullDocument"])
                self.save_token(stream.resume_token)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="process stored tracklets and exit")
    try:
        Matcher().run(ap.parse_args().once)
    except KeyboardInterrupt:
        print("stopped")
    except PyMongoError as exc:
        raise SystemExit(f"MongoDB error: {exc}")
