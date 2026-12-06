"""Create collections, schema validation, indexes (2dsphere, ESR compound, TTL, unique),
the time-series collection and the Atlas Vector Search index. Safe to run repeatedly.

    python setup_db.py           # create / update everything
    python setup_db.py --reset   # drop all project data first (fresh demo)
"""
import argparse
import json
import time

from pymongo import ASCENDING, DESCENDING, GEOSPHERE
from pymongo.errors import CollectionInvalid, OperationFailure
from pymongo.operations import SearchIndexModel

import config
from db import get_db

DATE = {"bsonType": "date"}
STR = {"bsonType": "string"}
NUM = {"bsonType": ["double", "int", "long", "decimal"]}

VALIDATORS = {
    "cameras": {"$jsonSchema": {
        "bsonType": "object", "required": ["_id", "name", "location"],
        "properties": {
            "name": STR,
            "location": {"bsonType": "object", "required": ["type", "coordinates"], "properties": {
                "type": {"enum": ["Point"]},
                "coordinates": {"bsonType": "array", "minItems": 2, "maxItems": 2, "items": NUM}}},
            "allowedHours": {"bsonType": ["array", "null"]},
            "loiterSec": {"bsonType": ["int", "long", "double", "null"]},
        }}},
    "tracklets": {"$jsonSchema": {
        "bsonType": "object",
        "required": ["cameraId", "localTrackId", "startTs", "endTs", "embedding", "reidModel", "createdAt"],
        "properties": {
            "cameraId": STR, "localTrackId": {"bsonType": ["int", "long"]},
            "startTs": DATE, "endTs": DATE, "createdAt": DATE,
            "embedding": {"bsonType": ["binData", "array"]},
            "reidModel": STR,
            "globalId": {"bsonType": ["string", "null"]},
            "numEmbeddings": {"bsonType": ["int", "long"], "minimum": 1},
            "thumbnail": {"bsonType": ["binData", "null"]},
            "snapshot": {"bsonType": ["binData", "null"]},
            "site": {"bsonType": ["string", "null"]},
        }}},
    "identities": {"$jsonSchema": {
        "bsonType": "object", "required": ["_id", "firstSeen", "lastSeen"],
        "properties": {"firstSeen": DATE, "lastSeen": DATE, "watchlist": {"bsonType": "bool"},
                       "cameras": {"bsonType": "array", "items": STR}}}},
    "transitions": {"$jsonSchema": {
        "bsonType": "object", "required": ["globalId", "fromCam", "toCam", "gapSec", "fused", "createdAt"],
        "properties": {"gapSec": NUM, "fused": NUM, "createdAt": DATE}}},
    "alerts": {"$jsonSchema": {
        "bsonType": "object", "required": ["type", "cameraId", "message", "ts", "createdAt"],
        "properties": {"type": {"enum": config.ALERT_TYPES},
                       "severity": {"enum": ["low", "medium", "high"]}, "ts": DATE, "createdAt": DATE}}},
    "object_events": {"$jsonSchema": {
        "bsonType": "object", "required": ["type", "cameraId", "label", "ts", "createdAt"],
        "properties": {"type": {"enum": ["unattended", "removed"]}, "label": STR, "cameraId": STR,
                       "takenByOther": {"bsonType": "bool"}, "ts": DATE, "createdAt": DATE}}},
    "incidents": {"$jsonSchema": {
        "bsonType": "object", "required": ["cameraId", "type", "startTs", "endTs", "createdAt"],
        "properties": {"cameraId": STR, "type": STR, "startTs": DATE, "endTs": DATE, "createdAt": DATE}}},
    "cases": {"$jsonSchema": {
        "bsonType": "object", "required": ["title", "status", "subjects", "createdAt"],
        "properties": {"title": STR, "status": {"enum": ["open", "closed"]},
                       "subjects": {"bsonType": "array", "items": STR}, "createdAt": DATE}}},
}
PROJECT_COLLECTIONS = list(VALIDATORS) + ["occupancy", "camera_links", "counters", "meta"]


def ensure_collection(db, name, validator=None, **opts):
    try:
        db.create_collection(name, validator=validator, **opts) if validator else db.create_collection(name, **opts)
        print(f"  created {name}")
    except CollectionInvalid:
        if validator:  # already exists -> keep the validator up to date
            db.command("collMod", name, validator=validator, validationLevel="moderate")
        print(f"  exists  {name}")


def ensure_vector_index(db):
    coll = db.tracklets
    definition = {"fields": [
        {"type": "vector", "path": "embedding", "numDimensions": config.EMB_DIM, "similarity": "cosine"},
        {"type": "filter", "path": "cameraId"},
        {"type": "filter", "path": "endTs"},
        {"type": "filter", "path": "startTs"},
        {"type": "filter", "path": "reidModel"},
        {"type": "filter", "path": "site"},
    ]}
    try:
        existing = list(coll.list_search_indexes(config.VECTOR_INDEX))
        if existing:
            coll.update_search_index(config.VECTOR_INDEX, definition)
            print(f"  vector index '{config.VECTOR_INDEX}' updated")
        else:
            coll.create_search_index(SearchIndexModel(definition=definition, name=config.VECTOR_INDEX,
                                                      type="vectorSearch"))
            print(f"  vector index '{config.VECTOR_INDEX}' created, waiting until it is queryable...")
        for _ in range(60):
            idx = next(iter(coll.list_search_indexes(config.VECTOR_INDEX)), {})
            if idx.get("queryable"):
                print("  vector index is READY")
                return
            time.sleep(5)
        print("  vector index still building - check Atlas UI > Search & Vector Search.")
    except OperationFailure as exc:
        print(f"\n  Could not create the vector index from the driver ({exc.details.get('errmsg', exc)}).")
        print("  Create it in Atlas UI: Database > Search & Vector Search > Create > Vector Search > JSON editor")
        print(f"  Database: {config.DB_NAME}  Collection: tracklets  Index name: {config.VECTOR_INDEX}")
        print(json.dumps(definition, indent=2))


def main(reset):
    db = get_db()
    if reset:
        for name in PROJECT_COLLECTIONS:
            db.drop_collection(name)
        print("dropped project collections")

    print("collections:")
    for name, validator in VALIDATORS.items():
        ensure_collection(db, name, validator)
    for name in ("camera_links", "counters", "meta"):
        ensure_collection(db, name)
    # Time-series collection: bucketed storage for per-frame people counts, auto-expires.
    ensure_collection(db, "occupancy",
                      timeseries={"timeField": "ts", "metaField": "cameraId", "granularity": "seconds"},
                      expireAfterSeconds=config.RETENTION_DAYS * 86400)

    print("indexes:")
    ttl = config.RETENTION_DAYS * 86400
    db.cameras.create_index([("location", GEOSPHERE)])
    # ESR rule: Equality (cameraId) -> Sort/Range (endTs)
    db.tracklets.create_index([("cameraId", ASCENDING), ("endTs", DESCENDING)])
    db.tracklets.create_index([("globalId", ASCENDING), ("startTs", ASCENDING)])
    db.tracklets.create_index([("createdAt", ASCENDING)], expireAfterSeconds=ttl)  # privacy TTL
    db.identities.create_index([("lastSeen", DESCENDING)])
    db.identities.create_index([("watchlist", ASCENDING)], partialFilterExpression={"watchlist": True})
    db.transitions.create_index([("fromCam", ASCENDING), ("toCam", ASCENDING)])
    db.alerts.create_index([("trackletId", ASCENDING), ("type", ASCENDING)], unique=True)  # idempotent alerts
    db.alerts.create_index([("createdAt", ASCENDING)], expireAfterSeconds=ttl)
    db.alerts.create_index([("globalId", ASCENDING)])
    db.tracklets.create_index([("cameraId", ASCENDING), ("localTrackId", ASCENDING)])  # object owner/taker
    db.object_events.create_index([("cameraId", ASCENDING), ("ts", DESCENDING)])
    db.object_events.create_index([("createdAt", ASCENDING)], expireAfterSeconds=ttl)
    db.incidents.create_index([("cameraId", ASCENDING), ("startTs", ASCENDING)])
    db.incidents.create_index([("createdAt", ASCENDING)], expireAfterSeconds=ttl)
    db.cases.create_index([("status", ASCENDING), ("createdAt", DESCENDING)])
    print("  2dsphere, compound (ESR), TTL, partial and unique indexes ok")

    print("cameras:")
    for cam in config.CAMERAS:
        db.cameras.replace_one({"_id": cam["_id"]}, {
            "_id": cam["_id"], "name": cam["name"],
            "location": {"type": "Point", "coordinates": [cam["lng"], cam["lat"]]},  # GeoJSON = [lng, lat]
            "allowedHours": cam.get("allowed_hours"),
            "site": cam.get("site"), "siteName": config.SITES.get(cam.get("site"), {}).get("name"),
            "loiterSec": cam.get("loiter_sec", config.LOITER_SEC),
        }, upsert=True)
        print(f"  {cam['_id']}: {cam['name']} ({cam.get('site')})")
    db.cameras.delete_many({"_id": {"$nin": [c["_id"] for c in config.CAMERAS]}})

    print("vector search:")
    ensure_vector_index(db)
    print("\nSetup complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="drop all project collections first")
    main(ap.parse_args().reset)
