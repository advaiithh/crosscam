"""Per-camera pipeline: YOLO detection (people + bags/laptops/phones) -> BoT-SORT single-camera tracking ->
OSNet Re-ID embeddings -> one 'tracklet' document per person-visit, plus object-custody events.

    python ingest.py --all                  # every camera of every site in parallel, as fast as possible
    python ingest.py --site campus --live   # one site, paced to real time (best for a live demo)
    python ingest.py --camera campus-c0 --show
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

import config
from custody import CustodyWatcher
from db import get_db, to_bson_vector


@dataclass
class Track:
    track_id: int
    first_ts: datetime
    last_ts: datetime
    emb_sum: np.ndarray | None = None
    n_emb: int = 0
    frames_seen: int = 0
    best_area: float = 0.0
    snap_area: float = 0.0
    thumb: bytes | None = None
    snapshot: bytes | None = None
    first_frame: int = 0
    last_frame: int = 0
    centers: list = field(default_factory=list)   # normalised [x, y] (0..1) of the feet point


def encode_thumb(frame, box):
    x1, y1, x2, y2 = (int(v) for v in box)
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return None
    ok, buf = cv2.imencode(".jpg", cv2.resize(crop, (64, 128)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


def encode_snapshot(frame, box, color=(40, 40, 255), label=None):
    """Small scene keyframe with the subject boxed: the evidence image for case files."""
    img = frame.copy()
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(img, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    h, w = img.shape[:2]
    if w > config.SNAPSHOT_WIDTH:
        img = cv2.resize(img, (config.SNAPSHOT_WIDTH, int(h * config.SNAPSHOT_WIDTH / w)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes() if ok else None


def downsample(points, n=60):
    if len(points) <= n:
        return points
    idx = np.linspace(0, len(points) - 1, n).round().astype(int)
    return [points[i] for i in idx]


def write_tracklet(db, cam, tr: Track, reid_name):
    if tr.n_emb < config.MIN_EMBEDDINGS:
        return False
    emb = tr.emb_sum / tr.n_emb                      # mean embedding of the whole visit
    emb = emb / (np.linalg.norm(emb) + 1e-12)       # more robust than any single frame
    db.tracklets.insert_one({
        "cameraId": cam["_id"],
        "site": cam.get("site"),
        "localTrackId": int(tr.track_id),
        "startTs": tr.first_ts,
        "endTs": tr.last_ts,
        "frames": [int(tr.first_frame), int(tr.last_frame)],   # video frame range (for the video wall)
        "dwellSec": round((tr.last_ts - tr.first_ts).total_seconds(), 2),
        "embedding": to_bson_vector(emb),
        "reidModel": reid_name,
        "numEmbeddings": int(tr.n_emb),
        "thumbnail": tr.thumb,
        "snapshot": tr.snapshot,
        "trajectory": downsample(tr.centers),          # normalised feet points, for heatmaps
        "globalId": None,                              # filled in by matcher.py
        "createdAt": datetime.now(timezone.utc),       # TTL anchor
    })
    print(f"[{cam['_id']}] tracklet track={tr.track_id} {tr.first_ts:%H:%M:%S}-{tr.last_ts:%H:%M:%S} "
          f"embs={tr.n_emb}")
    return True


def write_object_event(db, cam, ev, frame):
    color = (0, 0, 255) if ev["type"] == "removed" else (0, 200, 255)
    doc = {**ev, "cameraId": cam["_id"], "site": cam.get("site"), "createdAt": datetime.now(timezone.utc),
           "snapshot": encode_snapshot(frame, ev["box"], color, f"{ev['label']} {ev['type']}")}
    db.object_events.insert_one(doc)
    who = f" taker=track {ev['takerTrackId']}" if ev["type"] == "removed" else ""
    print(f"[{cam['_id']}] OBJECT {ev['type']} {ev['label']} owner=track {ev['ownerTrackId']}{who}")


def run_camera(cam_id, t0_iso, live=False, show=False):
    import torch
    from ultralytics import YOLO

    from reid import ReIDExtractor

    torch.set_num_threads(int(os.getenv("TORCH_THREADS", "2")))  # several cameras share the CPU
    cam = config.CAMERA_BY_ID[cam_id]
    src = config.video_path(cam)
    db = get_db()
    detector = YOLO(os.path.join(config.ROOT, config.YOLO_MODEL))
    reid = ReIDExtractor(device=config.DEVICE)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"[{cam_id}] cannot open video {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    offset = float(cam.get("start_offset_sec", 0))
    t0 = datetime.fromisoformat(t0_iso) + timedelta(seconds=offset)
    db.cameras.update_one({"_id": cam_id}, {"$set": {
        "frameSize": [width, height], "fps": fps, "frames": n_frames, "videoStart": t0}})
    # Labelled theft incidents (store cameras): the dataset's Shoplifting clips become timed incidents, the
    # way an anti-theft gate or a cashier would raise them. CrossCam then works out who was there.
    db.incidents.delete_many({"cameraId": cam_id})
    incidents = [{"cameraId": cam_id, "site": cam.get("site"), "type": "shoplifting", "clip": s["clip"],
                  "source": "MNNIT dataset label (stands in for an EAS gate / staff report)",
                  "startTs": t0 + timedelta(seconds=s["startSec"]), "endTs": t0 + timedelta(seconds=s["endSec"]),
                  "videoSec": [s["startSec"], s["endSec"]], "createdAt": datetime.now(timezone.utc)}
                 for s in cam.get("segments", []) if s["label"] == "shoplifting"]
    if incidents:
        db.incidents.insert_many(incidents)
    if live:  # wait until this camera "starts recording"
        time.sleep(max(0.0, t0.timestamp() - time.time()))

    os.makedirs(os.path.join(config.RUNS_DIR, "boxes"), exist_ok=True)
    box_log = open(os.path.join(config.RUNS_DIR, "boxes", f"{cam_id}.jsonl"), "w", encoding="utf-8")
    with open(os.path.join(config.RUNS_DIR, "boxes", f"{cam_id}.meta.json"), "w", encoding="utf-8") as f:
        json.dump({"cameraId": cam_id, "video": src, "fps": fps, "stride": config.VID_STRIDE,
                   "size": [width, height], "t0": t0.isoformat()}, f)

    custody = CustodyWatcher(width, stationary_sec=config.OBJ_STATIONARY_SEC,
                             stationary_frac=config.OBJ_STATIONARY_FRAC, near_frac=config.OBJ_NEAR_FRAC,
                             unattended_sec=config.UNATTENDED_SEC, lost_sec=config.OBJ_LOST_SEC,
                             min_hit_ratio=config.OBJ_MIN_HIT_RATIO)
    min_h = cam.get("min_box_h", config.MIN_BOX_H)
    stride = config.VID_STRIDE
    active: dict[int, Track] = {}
    occ_buf = []
    frame_idx = -stride
    classes = [config.PERSON_CLASS, *config.OBJECT_CLASSES]
    print(f"[{cam_id}] started ({cam['name']}, {width}x{height} @ {fps:.1f} fps, stride {stride})")

    results = detector.track(source=src, stream=True, persist=True, classes=classes,
                             conf=min(config.DET_CONF, config.OBJ_CONF), tracker=config.TRACKER_CFG,
                             vid_stride=stride, device=config.DEVICE, verbose=False)
    for res in results:
        frame_idx += stride
        ts = t0 + timedelta(seconds=frame_idx / fps)
        if live:
            time.sleep(max(0.0, ts.timestamp() - time.time()))
        frame = res.orig_img
        seen = set()
        persons, objects, logged = [], [], []

        boxes = res.boxes
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.int().cpu().tolist()
            conf = boxes.conf.cpu().numpy()
            embed_idx = []
            for i, (tid, box, c) in enumerate(zip(ids, xyxy, cls)):
                logged.append([tid, c, *[round(float(v), 1) for v in box]])
                if c != config.PERSON_CLASS:
                    if conf[i] >= config.OBJ_CONF and c in config.OBJECT_CLASSES:
                        objects.append((tid, config.OBJECT_CLASSES[c], box.tolist()))
                    continue
                if conf[i] < config.DET_CONF:
                    continue
                persons.append((tid, box.tolist()))
                seen.add(tid)
                tr = active.get(tid)
                if tr is None:
                    tr = active[tid] = Track(tid, ts, ts, first_frame=frame_idx)
                tr.last_ts, tr.last_frame = ts, frame_idx
                tr.frames_seen += 1
                w, h = box[2] - box[0], box[3] - box[1]
                tr.centers.append([round(float((box[0] + w / 2) / width), 4), round(float(box[3] / height), 4)])
                if h >= min_h and (tr.frames_seen - 1) % config.EMBED_EVERY == 0:
                    embed_idx.append(i)
                area = float(w * h)
                if config.STORE_THUMBNAILS and area > tr.best_area:
                    tr.best_area = area
                    tr.thumb = encode_thumb(frame, box)
                if config.STORE_SNAPSHOTS and area > tr.snap_area * 1.15:
                    tr.snap_area = area
                    tr.snapshot = encode_snapshot(frame, box)
            if embed_idx:
                embs = reid(frame, xyxy[embed_idx])
                for j, i in enumerate(embed_idx):
                    tr = active[ids[i]]
                    tr.emb_sum = embs[j].copy() if tr.emb_sum is None else tr.emb_sum + embs[j]
                    tr.n_emb += 1

        box_log.write(json.dumps({"f": frame_idx, "b": logged}) + "\n")
        for ev in custody.update(ts, objects, persons):
            write_object_event(db, cam, ev, frame)

        occ_buf.append({"ts": ts, "cameraId": cam_id, "count": len(seen)})
        if len(occ_buf) >= 50:
            db.occupancy.insert_many(occ_buf, ordered=False)
            occ_buf = []

        for tid in [t for t, tr in active.items() if (ts - tr.last_ts).total_seconds() > config.LOST_SEC]:
            write_tracklet(db, cam, active.pop(tid), reid.name)

        if show:
            cv2.imshow(cam_id, res.plot())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    for tr in active.values():
        write_tracklet(db, cam, tr, reid.name)
    if occ_buf:
        db.occupancy.insert_many(occ_buf, ordered=False)
    box_log.close()
    print(f"[{cam_id}] finished")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", help="camera id from config.CAMERAS")
    ap.add_argument("--site", help="every camera of one site, in parallel")
    ap.add_argument("--all", action="store_true", help="every camera of every site, in parallel")
    ap.add_argument("--live", action="store_true", help="pace processing to real time")
    ap.add_argument("--show", action="store_true", help="show annotated video window (single camera)")
    ap.add_argument("--t0", help="ISO timestamp for video time 0 (default: now)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2),
                    help="cameras processed at the same time (each uses several CPU threads)")
    args = ap.parse_args()
    t0 = args.t0 or (datetime.now(timezone.utc) + timedelta(seconds=10)).isoformat()  # time for models to load

    if args.camera:
        run_camera(args.camera, t0, args.live, args.show)
        return
    cams = config.cameras_of(args.site) if args.site else config.CAMERAS if args.all else None
    if not cams:
        ap.error("pass --camera <id>, --site <site> or --all")
    if args.live:  # live pacing needs every camera running at once
        procs = [mp.Process(target=run_camera, args=(c["_id"], t0, True, False)) for c in cams]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
    else:
        with mp.Pool(min(args.workers, len(cams))) as pool:
            pool.starmap(run_camera, [(c["_id"], t0, False, False) for c in cams])


if __name__ == "__main__":
    main()
