"""Central configuration. Sites group cameras that watch one place; everything else has sane defaults.

Footage (see videos/CREDITS.md):
  * store   - MNNIT Allahabad Shoplifting Dataset (CC BY 4.0), staged by students in an Indian lab.
  * campus  - EPFL CVLab multi-camera pedestrian videos ("campus", 3 synchronised cameras), research use.
  * terrace - EPFL CVLab multi-camera pedestrian videos ("terrace", 4 synchronised cameras), research use.
"""
import json
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- MongoDB
MONGODB_URI = os.getenv("MONGODB_URI", "")
DB_NAME = os.getenv("DB_NAME", "crosscam")
VECTOR_INDEX = "tracklet_vector_index"
EMB_DIM = 512                     # OSNet and the ResNet18 fallback both output 512-d
USE_BINARY_VECTORS = True         # store float32 BSON vectors (~3x smaller than arrays of doubles)
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "7"))  # TTL: raw sightings auto-delete (privacy)
LOCAL_TZ = os.getenv("LOCAL_TZ", "Asia/Kolkata")

# ---------------------------------------------------------------- Sites
# overlap_sec: cameras of this site film the SAME area (synchronised, overlapping views), so one person
#              can be on two of them at the same moment. 0 = views don't overlap (classic hand-over).
SITES = {
    "store": {
        "name": "Store Theft Case",
        "place": "MNNIT Allahabad CV Lab, Prayagraj (staged)",
        "story": "Staged shop scenes: people browse the shelves; some hide items under clothing or in bags.",
        "credit": "Shoplifting Dataset (2022), CV Laboratory MNNIT Allahabad, Mendeley Data, "
                  "doi:10.17632/r3yjf35hzr, CC BY 4.0",
        "overlap_sec": 0,
    },
    "campus": {
        "name": "Campus Plaza - Unattended Bag",
        "place": "EPFL campus, Lausanne",
        "story": "People cross a plaza filmed by 3 synchronised cameras while a bag lies on the ground.",
        "credit": "EPFL CVLab Multi-camera Pedestrian Videos (campus4), Fleuret et al., TPAMI 2008",
        "overlap_sec": 600,
    },
    "terrace": {
        "name": "Terrace - Multi-camera Tracking",
        "place": "EPFL terrace, Lausanne",
        "story": "Up to 7 people walk around a terrace filmed by 4 synchronised cameras for 3.5 minutes.",
        "credit": "EPFL CVLab Multi-camera Pedestrian Videos (terrace1), Fleuret et al., TPAMI 2008",
        "overlap_sec": 600,
    },
}

# ---------------------------------------------------------------- Cameras
# location = where the camera physically is (used by $geoNear to find neighbouring cameras).
# start_offset_sec = how many seconds after the site's first camera this video started recording.
# allowed_hours = [start, end) local hours when people are allowed; outside -> alert. None = no rule.
# min_box_h = smallest person height (px) worth embedding; low-resolution cameras need a lower value.
_EPFL = {"start_offset_sec": 0, "allowed_hours": None, "min_box_h": 50}
CAMERAS = [
    # campus4: 360x288, 80 s
    {"_id": "campus-c0", "site": "campus", "name": "Plaza North", "lat": 46.51905, "lng": 6.56610,
     "video": "videos/campus/c0.avi", **_EPFL},
    {"_id": "campus-c1", "site": "campus", "name": "Plaza East", "lat": 46.51895, "lng": 6.56640,
     "video": "videos/campus/c1.avi", **_EPFL},
    {"_id": "campus-c2", "site": "campus", "name": "Plaza South", "lat": 46.51880, "lng": 6.56615,
     "video": "videos/campus/c2.avi", **_EPFL},
    # terrace1: 360x288, 200 s
    {"_id": "terrace-c0", "site": "terrace", "name": "Terrace West", "lat": 46.52260, "lng": 6.56520,
     "video": "videos/terrace/c0.avi", **_EPFL, "loiter_sec": None},
    {"_id": "terrace-c1", "site": "terrace", "name": "Terrace North", "lat": 46.52275, "lng": 6.56545,
     "video": "videos/terrace/c1.avi", **_EPFL, "loiter_sec": None},
    {"_id": "terrace-c2", "site": "terrace", "name": "Terrace East", "lat": 46.52262, "lng": 6.56572,
     "video": "videos/terrace/c2.avi", **_EPFL, "loiter_sec": None},
    {"_id": "terrace-c3", "site": "terrace", "name": "Terrace South", "lat": 46.52245, "lng": 6.56548,
     "video": "videos/terrace/c3.avi", **_EPFL, "loiter_sec": None},
]
# Store cameras come from videos/store/cameras.json (written by scripts/prepare_videos.py), so the
# camera list always matches the clips that were actually prepared.
_STORE_JSON = os.path.join(ROOT, "videos", "store", "cameras.json")
if os.path.exists(_STORE_JSON):
    with open(_STORE_JSON, encoding="utf-8") as _f:
        CAMERAS += json.load(_f)

CAMERA_BY_ID = {c["_id"]: c for c in CAMERAS}


def cameras_of(site):
    return [c for c in CAMERAS if c.get("site") == site]


def video_path(cam):
    return cam["video"] if os.path.isabs(cam["video"]) else os.path.join(ROOT, cam["video"])


def camera_overlap_sec(cam_a, cam_b):
    """How far AFTER a new visit on cam_a starts a candidate visit on cam_b may still end."""
    if cam_a == cam_b:
        return OVERLAP_SEC
    a, b = CAMERA_BY_ID.get(cam_a, {}), CAMERA_BY_ID.get(cam_b, {})
    if a.get("site") and a.get("site") == b.get("site"):
        return max(OVERLAP_SEC, SITES.get(a["site"], {}).get("overlap_sec", 0))
    return OVERLAP_SEC


# ---------------------------------------------------------------- Vision
DEVICE = os.getenv("DEVICE", "cpu")          # "cpu" or "cuda:0"
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")
TRACKER_CFG = "botsort.yaml"                 # single-camera tracker shipped with Ultralytics
DET_CONF = 0.3
VID_STRIDE = int(os.getenv("VID_STRIDE", "2"))  # process every Nth frame
REID_BACKEND = os.getenv("REID_BACKEND", "auto")  # auto | osnet | resnet
REID_WEIGHTS = os.getenv("REID_WEIGHTS", "osnet_x0_25_msmt17.pt")  # BoxMOT downloads it on first use
EMBED_EVERY = 3          # embed each track every Nth processed frame
MIN_BOX_H = 80           # px default; cameras can override with min_box_h
MIN_EMBEDDINGS = 3       # a tracklet needs at least this many embeddings to be stored
LOST_SEC = 2.0           # track not seen for this long -> tracklet closed and written
STORE_THUMBNAILS = True  # 64x128 jpeg per tracklet; set False for embeddings-only privacy mode
STORE_SNAPSHOTS = True   # one small scene keyframe per tracklet (evidence for case files)
SNAPSHOT_WIDTH = 480
RUNS_DIR = os.path.join(ROOT, "runs")  # per-frame box logs + rendered videos (local files, not MongoDB)

# ---------------------------------------------------------------- Object custody (theft analysis)
# COCO classes watched for "left behind" and "taken by someone else".
OBJECT_CLASSES = {24: "backpack", 26: "handbag", 28: "suitcase", 63: "laptop", 67: "cell phone"}
PERSON_CLASS = 0
OBJ_CONF = 0.3
OBJ_STATIONARY_SEC = 3.0     # object must sit still this long to count as "placed"
OBJ_STATIONARY_FRAC = 0.04   # max centre drift (fraction of frame width) to count as still
OBJ_NEAR_FRAC = 0.12         # person counts as "with" the object within this fraction of frame width
UNATTENDED_SEC = 20.0        # placed object with nobody near for this long -> unattended alert
OBJ_LOST_SEC = 5.0           # placed object unseen (spot clear) this long -> it was removed
OBJ_MIN_HIT_RATIO = 0.6      # ...but only if it was detected in at least this share of frames

# ---------------------------------------------------------------- Cross-camera matching
NEIGHBOUR_RADIUS_M = 150   # $geoNear radius: only cameras this close can hand a person over
MAX_GAP_SEC = 120          # default window when the camera-to-camera transit time is not learned yet
OVERLAP_SEC = 2            # tolerate small overlap between non-overlapping camera views
NUM_CANDIDATES = 200       # HNSW candidates examined by $vectorSearch
LIMIT = 15                 # candidates returned
W_APPEARANCE = 0.8         # ranking weight of appearance vs. transit-time plausibility
MIN_TIME_LIKELIHOOD = 0.05  # transit-time veto
# vectorSearchScore for cosine = (1 + cos) / 2. Thresholds differ per Re-ID model.
APP_THRESHOLDS = {"osnet_x0_25_msmt17": float(os.getenv("APP_THRESHOLD", "0.80")),
                  "resnet18_imagenet": 0.93}
DEFAULT_APP_THRESHOLD = 0.85
MIN_LINK_SAMPLES = 3        # learned camera link is trusted after this many confident transitions
MIN_STD_SEC = 2.0
LINK_LEARN_MIN_SCORE = 0.85  # only confident matches teach the camera graph
RELEARN_EVERY = 5            # re-learn camera links after every N matches

# ---------------------------------------------------------------- Alerts & risk
LOITER_SEC = 45
REVISIT_MIN = 3              # same person entering one camera view this many times -> "casing" alert
# Risk score: points per alert type (capped at 100), see analytics.risk_board
RISK_WEIGHTS = {"theft_incident": 35, "object_taken": 50, "watchlist": 40, "after_hours": 30,
                "revisit": 20, "unattended_object": 20, "loitering": 15}
ALERT_TYPES = list(RISK_WEIGHTS)
