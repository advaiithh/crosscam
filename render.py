"""Render a "video wall" per site: every camera of the site in one grid, people boxed and labelled with their
GLOBAL person ID (same colour on every camera), watched objects outlined, theft incidents bannered.

It replays the per-frame boxes ingest.py logged (runs/boxes/*.jsonl) and looks up which global ID the matcher
gave each camera-local track, so it shows exactly what MongoDB decided.

    python render.py              # all sites -> runs/videos/<site>.mp4 (H.264, plays in the browser)
    python render.py --site campus
"""
import argparse
import colorsys
import hashlib
import json
import os
import subprocess
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import cv2
import numpy as np

import config
from db import get_db

CELL_W, CELL_H = 480, 360
HEADER = 26
TZ = ZoneInfo(config.LOCAL_TZ)


def person_color(gid):
    """Stable, bright BGR colour per global ID."""
    if not gid:
        return (150, 150, 150)
    h = int(hashlib.md5(gid.encode()).hexdigest()[:6], 16) / 0xFFFFFF
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def label(img, text, org, color, scale=0.45, thickness=1):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + 2), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0) if lum > 140 else (255, 255, 255), thickness, cv2.LINE_AA)


class CameraFeed:
    def __init__(self, db, cam):
        self.cam = cam
        base = os.path.join(config.RUNS_DIR, "boxes", cam["_id"])
        with open(base + ".meta.json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.frames = {}
        with open(base + ".jsonl", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                self.frames[row["f"]] = row["b"]
        self.gid = {d["localTrackId"]: d["globalId"] for d in
                    db.tracklets.find({"cameraId": cam["_id"]}, {"localTrackId": 1, "globalId": 1})}
        self.incidents = [(i["videoSec"][0], i["videoSec"][1], i.get("clip")) for i in
                          db.incidents.find({"cameraId": cam["_id"]})]
        self.taken = [(e["lastSeenTs"], e) for e in db.object_events.find({"cameraId": cam["_id"]}, {"snapshot": 0})]
        self.cap = cv2.VideoCapture(self.meta["video"])
        self.fps = self.meta["fps"]
        self.t0 = datetime.fromisoformat(self.meta["t0"])
        self.sx = CELL_W / self.meta["size"][0]
        self.sy = (CELL_H - HEADER) / self.meta["size"][1]
        self.done = False

    def frame(self, idx):
        """Composite cell for video frame idx (reads sequentially; idx advances by the ingest stride)."""
        cell = np.zeros((CELL_H, CELL_W, 3), np.uint8)
        img = None
        if not self.done:
            ok, img = self.cap.read()
            for _ in range(self.meta["stride"] - 1):   # skip the frames ingest skipped
                self.cap.grab()
            if not ok:
                self.done, img = True, None
        sec = idx / self.fps
        ts = (self.t0 + timedelta(seconds=sec)).astimezone(TZ)
        if img is None:
            cv2.putText(cell, "RECORDING ENDED", (CELL_W // 2 - 95, CELL_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (90, 90, 90), 2, cv2.LINE_AA)
        else:
            view = cv2.resize(img, (CELL_W, CELL_H - HEADER))
            for tid, cls, x1, y1, x2, y2 in self.frames.get(idx, []):
                p1 = (int(x1 * self.sx), int(y1 * self.sy))
                p2 = (int(x2 * self.sx), int(y2 * self.sy))
                if cls == config.PERSON_CLASS:
                    gid = self.gid.get(tid)
                    color = person_color(gid)
                    cv2.rectangle(view, p1, p2, color, 2 if gid else 1)
                    if gid:
                        label(view, gid, (p1[0], max(14, p1[1])), color)
                elif cls in config.OBJECT_CLASSES:
                    cv2.rectangle(view, p1, p2, (0, 215, 255), 2)
                    label(view, config.OBJECT_CLASSES[cls], (p1[0], min(view.shape[0] - 2, p2[1] + 14)),
                          (0, 215, 255), 0.38)
            theft = next((c for s, e, c in self.incidents if s <= sec <= e), None)
            if theft:
                cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (0, 0, 255), 4)
                label(view, f"SHOPLIFTING REPORTED  (clip {theft})", (8, view.shape[0] - 10), (0, 0, 230), 0.5)
            cell[HEADER:] = view
        cv2.putText(cell, self.cam["name"].upper(), (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1,
                    cv2.LINE_AA)
        cv2.putText(cell, ts.strftime("%H:%M:%S"), (CELL_W - 78, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (120, 230, 255), 1, cv2.LINE_AA)
        if not self.done:
            cv2.circle(cell, (CELL_W - 90, 13), 4, (0, 0, 255), -1)  # REC dot
        return cell


def render_site(db, site, out_dir):
    cams = [c for c in config.cameras_of(site)
            if os.path.exists(os.path.join(config.RUNS_DIR, "boxes", c["_id"] + ".jsonl"))]
    if not cams:
        print(f"[{site}] no ingested cameras, skipped")
        return None
    feeds = [CameraFeed(db, c) for c in cams]
    cols = 1 if len(feeds) == 1 else 2
    rows = (len(feeds) + cols - 1) // cols
    W, H = cols * CELL_W, rows * CELL_H
    stride = feeds[0].meta["stride"]
    out_fps = feeds[0].fps / stride
    n = max(max(f.frames) if f.frames else 0 for f in feeds)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{site}.mp4")
    import imageio_ffmpeg

    proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                             "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{out_fps}", "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "26",
                             "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for idx in range(0, n + 1, stride):
        canvas = np.full((H, W, 3), 18, np.uint8)
        for k, feed in enumerate(feeds):
            r, c = divmod(k, cols)
            canvas[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W] = feed.frame(idx)
        for k in range(1, cols):
            cv2.line(canvas, (k * CELL_W, 0), (k * CELL_W, H), (60, 60, 60), 1)
        for k in range(1, rows):
            cv2.line(canvas, (0, k * CELL_H), (W, k * CELL_H), (60, 60, 60), 1)
        if len(feeds) % cols:  # empty last cell -> site info panel
            x0, y0 = (len(feeds) % cols) * CELL_W, (rows - 1) * CELL_H
            info = config.SITES[site]
            for i, line in enumerate(["CROSSCAM", info["name"], info["place"], "", "colour = one person",
                                      "across every camera"]):
                cv2.putText(canvas, line, (x0 + 24, y0 + 60 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8 if i == 0 else 0.55, (120, 230, 255) if i == 0 else (210, 210, 210),
                            2 if i == 0 else 1, cv2.LINE_AA)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"[{site}] wrote {out} ({n // stride} frames, {len(feeds)} cameras)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", help="one site (default: all)")
    args = ap.parse_args()
    db = get_db()
    for site in [args.site] if args.site else list(config.SITES):
        render_site(db, site, os.path.join(config.RUNS_DIR, "videos"))


if __name__ == "__main__":
    main()
