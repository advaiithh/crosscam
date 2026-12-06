"""MongoDB connection and vector encoding helpers."""
from functools import lru_cache

from pymongo import MongoClient

import config

try:  # PyMongo >= 4.10 can store vectors as compact BSON binData (float32)
    from bson.binary import Binary, BinaryVectorDtype

    _HAS_BINVEC = True
except ImportError:
    Binary = None
    _HAS_BINVEC = False


@lru_cache(maxsize=1)
def get_client() -> MongoClient:
    if not config.MONGODB_URI:
        raise SystemExit("MONGODB_URI is not set. Copy .env.example to .env and paste your Atlas connection string.")
    # tz_aware=True -> datetimes come back timezone-aware (UTC), so time maths is always correct.
    return MongoClient(config.MONGODB_URI, tz_aware=True, appname="crosscam")


def get_db():
    return get_client()[config.DB_NAME]


def to_bson_vector(vec):
    """numpy/list -> float32 BSON vector (or a plain list on older PyMongo)."""
    values = [float(x) for x in vec]
    if config.USE_BINARY_VECTORS and _HAS_BINVEC:
        return Binary.from_vector(values, BinaryVectorDtype.FLOAT32)
    return values


def from_bson_vector(value):
    if _HAS_BINVEC and isinstance(value, Binary):
        return list(value.as_vector().data)
    return list(value)
