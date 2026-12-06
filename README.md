# CrossCam: cross-camera person re-identification on MongoDB Atlas

CrossCam follows a person across several CCTV cameras in near real time. It notices that the person who left the **Main Gate** camera is the same person who appeared in the **Lobby** camera 40 seconds later. It gives them one global ID, draws their path on a map, and raises alerts.

Most open-source multi-camera tracking projects match people *offline* with NumPy after all the video has been processed. In CrossCam, **MongoDB Atlas does the matching while the video is still coming in.** Vector Search, geospatial queries, change streams, transactions and aggregations together decide who is who.

## What it is built on
| Layer | Source | What CrossCam adds |
|---|---|---|
| Person detection | Ultralytics YOLOv8 | – |
| Single-camera tracking | BoT-SORT (shipped with Ultralytics) | – |
| Re-ID embeddings | **BoxMOT** OSNet `osnet_x0_25_msmt17` (falls back to ResNet18 if BoxMOT is not installed) | Mean embedding per visit ("tracklet") |
| Cross-camera association | *(BoxMOT tracks one camera at a time)* | **Online association inside MongoDB**: vector search pre-filtered by space and time, a camera graph that learns transit times, transactions |
| Spatio-temporal constraints | Idea from STAC (arXiv 2401.15288) and PoseTrack (CVPRW 2024) | Implemented as `$geoNear` plus **learned** time windows pushed into the `$vectorSearch` filter |

## Architecture
```mermaid
flowchart LR
  V1[cam1 video] --> I[ingest.py<br/>YOLO + BoT-SORT + OSNet]
  V2[cam2 video] --> I
  V3[cam3 video] --> I
  I -->|tracklet docs<br/>512-d float32 vector| T[(tracklets)]
  I -->|per-frame counts| O[(occupancy<br/>time-series)]
  T -->|change stream insert| M[matcher.py]
  M -->|$geoNear| C[(cameras 2dsphere)]
  M -->|read learned windows| L[(camera_links)]
  M -->|$vectorSearch + filter| T
  M -->|transaction| ID[(identities)] & TR[(transitions)]
  TR -->|$group + $merge| L
  T -->|change stream insert/update| A[alerts.py] --> AL[(alerts)]
  D[dashboard.py] --> T & ID & AL & O & L
```

## Where each MongoDB feature is used, and why
| MongoDB feature | Where | Why it's the right tool |
|---|---|---|
| **Atlas Vector Search** (`$vectorSearch`, cosine, HNSW) | `matcher.py`, photo search | Finds people who look the same among thousands of visits |
| **Vector Search pre-filters** (`cameraId`, `endTs`, `reidModel`) with `$or` per camera | `matcher.py` | Only searches neighbouring cameras in a plausible time window. That's faster, and it rules out "teleporting" matches |
| **BSON float32 vectors** (`BinaryVectorDtype.FLOAT32`) | `db.py` | About 3× less storage than arrays of doubles |
| **Geospatial** (`2dsphere`, `$geoNear`) | `matcher.py` | Decides which cameras can hand a person over to each other |
| **Change streams** with a saved **resume token** | `matcher.py`, `alerts.py` | Reacts to each event without polling, and picks up where it left off after a crash |
| **Multi-document transactions** | `matcher.py` | Assigning an ID, updating the identity and logging the transition happen together or not at all |
| **Aggregation**: `$group`, `$stdDevSamp`, `$merge` | `analytics.learn_camera_links` | **Self-calibrating camera graph**: transit times are learned from data |
| **Aggregation**: `$lookup`, `$dateDiff`, `$dateTrunc`, `$addToSet` | `analytics.py` | Person paths, unique visitors per hour, dwell times |
| **Time-series collection** (+ `expireAfterSeconds`) | `occupancy` | Compact bucketed storage for per-frame people counts |
| **TTL indexes** | tracklets, alerts | Privacy by design: raw sightings delete themselves after `RETENTION_DAYS` |
| **`$jsonSchema` validation** | every collection | Bad data (for example wrong timestamp types) is rejected at the database |
| **ESR compound index** `{cameraId: 1, endTs: -1}` | tracklets | Equality, then Sort/Range |
| **Partial index** `{watchlist: 1}` where `watchlist: true` | identities | Small index over only the few flagged people |
| **Unique index** `(trackletId, type)` | alerts | Each alert fires exactly once, even after a restart |
| **Atomic counter** (`findOneAndUpdate` + `$inc`) | `counters` | Readable person IDs: P-0001, P-0002… |
| **Bounded array** (`$push` with `$each` + `$slice`) | identities.recentPath | A document can't grow without limit |

## Features beyond a standard multi-camera tracker
1. **Real-time cross-camera matching:** a tracklet is matched within milliseconds of being written.
2. **Self-learning camera graph:** after a few confident matches, CrossCam learns, for example, "Gate → Lobby takes 35 ± 6 s". It then narrows the vector-search filter to that window and ranks candidates by how plausible their transit time is.
3. **Search by photo:** upload a photo and see every place that person was seen.
4. **Watchlist:** flag a person once, and get an alert when they re-appear on *any* camera.
5. **After-hours and loitering alerts**, configured per camera.
6. **Privacy-first:** only 512-d embeddings and optional 64×128 thumbnails are stored. Raw video is never stored, and everything expires automatically.

## Run it
**1. MongoDB Atlas** (the free M0 tier works): create a cluster, add a database user, allow your IP, and copy the connection string.

**2. Install** (Python 3.10–3.13):
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install boxmot            # recommended: OSNet Re-ID model. If it fails, ResNet18 is used instead.
cp .env.example .env          # paste your MONGODB_URI
```

**3. Videos:** put 2–3 clips in `videos/` named `cam1.mp4`, `cam2.mp4`, `cam3.mp4`. The best demo is **your own recording**: put 2–3 phones in different spots (corridor, room door, stairs), start them together, and walk past each one with a couple of friends. Wear different colours. Edit `CAMERAS` in `config.py` to set names, approximate lat/lng and `start_offset_sec`.

**4. Set up the database:**
```bash
python setup_db.py          # collections, validators, indexes, time-series, vector index
python -m pytest -q         # unit tests for the scoring logic
```
If the vector index can't be created from the driver, the script prints the JSON so you can paste it into Atlas UI → Search & Vector Search.

**5. Run** (4 terminals):
```bash
python matcher.py
python alerts.py
python ingest.py --all --live
streamlit run dashboard.py
```
Offline alternative: run `python ingest.py --all` first, then start `python matcher.py`. It processes the backlog in time order.

Reset for a fresh demo: `python setup_db.py --reset`

## Tuning
- `matcher.py` prints the best appearance score for every new person. If the same person keeps getting new IDs, lower `APP_THRESHOLDS` in `config.py`. If different people get merged, raise it.
- `NEIGHBOUR_RADIUS_M`: increase it if your cameras are far apart.
- `VID_STRIDE`: increase it on slow laptops.

## Limitations (and what I'd do next)
- Assumes cameras with non-overlapping views. Overlapping views would need ground-plane homography.
- One mean embedding per visit. Next step: store several embeddings per identity (front and back views).
- Off-the-shelf OSNet. Next step: fine-tune it on local footage.
- No face recognition, by design.

## Licence
Ultralytics and BoxMOT are AGPL-3.0, so this project is released under AGPL-3.0 too.
