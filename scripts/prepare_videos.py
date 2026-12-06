"""Build the store cameras from the MNNIT Allahabad Shoplifting Dataset (CC BY 4.0).

The dataset is ~180 short clips (5-20 s) filmed at one shop-counter set-up (640x480) plus a second room
(1920x1080). The same actors appear in many clips, sometimes just browsing ("Normal") and sometimes
stealing ("Shoplifting"). This script stitches chosen clips into one continuous recording per camera,
with a few seconds of an empty frame between clips (a person "walks out" and later comes back), so that:

  * the same people return to the counter several times  -> Re-ID links their visits (revisit alerts)
  * the dataset's Shoplifting label becomes a timed theft incident, like an anti-theft (EAS) gate alarm,
    and CrossCam answers "who was there, and when else did they come?"

    python -m scripts.prepare_videos            # expects videos/raw/mnnit/Dataset/{Normal,Shoplifting}
Writes videos/store/counter.mp4, videos/store/aisle.mp4, videos/store/cameras.json (read by config.py).
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "videos", "raw", "mnnit", "Dataset")
OUT = os.path.join(ROOT, "videos", "store")
GAP_SEC = 4.0  # empty frames between clips: longer than ingest's LOST_SEC, so every clip is a new visit

# Counter camera: round 1 everyone browses, then people come back, several of them to steal.
# Clips were picked from the contact sheet so each actor appears 2-3 times, never back to back.
COUNTER = [
    "N2", "N3", "N6", "N21", "N31", "N35", "N41", "N65", "N71",          # round 1: browsing
    "S52", "S60", "S14", "S65", "S32", "S37", "S41", "S26", "S71",       # round 2: shoplifting
    "N44", "S17", "N58", "S55", "S44", "S80",                            # round 3: repeat visits
]
# Aisle camera (second room, 1080p).
AISLE = ["N89", "S88", "N90", "S89", "S90", "S91", "S92", "S93"]


def clip_path(code):
    kind = {"N": "Normal", "S": "Shoplifting"}[code[0]]
    return os.path.join(RAW, kind, f"{kind} ({code[1:]}).mp4")


def stitch(codes, out_path, size, fps=30.0):
    w, h = size
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    t, segments, empty = 0.0, [], None
    for code in codes:
        cap = cv2.VideoCapture(clip_path(code))
        if not cap.isOpened():
            raise SystemExit(f"missing clip {clip_path(code)}")
        start, n = t, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            writer.write(frame)
            n += 1
        cap.release()
        t += n / fps
        segments.append({"clip": code, "label": "shoplifting" if code[0] == "S" else "normal",
                         "startSec": round(start, 2), "endSec": round(t, 2)})
        # the gap is a plain black frame: nobody in view. (A blurred copy of a real frame still showed a
        # person that YOLO kept detecting, which created a fake "ghost" identity in every gap.)
        if empty is None:
            empty = np.zeros((h, w, 3), np.uint8)
        for _ in range(int(GAP_SEC * fps)):
            writer.write(empty)
        t += GAP_SEC
    writer.release()
    print(f"wrote {out_path}: {len(codes)} clips, {t:.0f} s")
    return segments


def main():
    if not os.path.isdir(RAW):
        sys.exit(f"Dataset not found at {RAW}. Download it from https://doi.org/10.17632/r3yjf35hzr "
                 "and unzip so that Dataset/Normal and Dataset/Shoplifting exist.")
    os.makedirs(OUT, exist_ok=True)
    counter = stitch(COUNTER, os.path.join(OUT, "counter.mp4"), (640, 480))
    aisle = stitch(AISLE, os.path.join(OUT, "aisle.mp4"), (960, 540))
    base = {"site": "store", "start_offset_sec": 0, "min_box_h": 120}
    cameras = [
        {"_id": "store-counter", "name": "Counter Cam", "lat": 25.49210, "lng": 81.86390,
         "video": "videos/store/counter.mp4", "allowed_hours": [9, 21], "loiter_sec": 25,
         "segments": counter, **base},
        {"_id": "store-aisle", "name": "Aisle Cam", "lat": 25.49222, "lng": 81.86405,
         "video": "videos/store/aisle.mp4", "allowed_hours": [9, 21], "loiter_sec": 25,
         "segments": aisle, **base},
    ]
    with open(os.path.join(OUT, "cameras.json"), "w", encoding="utf-8") as f:
        json.dump(cameras, f, indent=1)
    n_theft = sum(s["label"] == "shoplifting" for c in cameras for s in c["segments"])
    print(f"wrote videos/store/cameras.json ({len(cameras)} cameras, {n_theft} labelled shoplifting incidents)")


if __name__ == "__main__":
    main()
