"""One command for the whole demo: prepare footage -> fresh database -> ingest every camera -> match identities ->
raise alerts -> render the video walls. Then start the dashboard.

    python run_demo.py                 # everything (about 20-30 min on a laptop CPU)
    python run_demo.py --site campus   # just one site (campus is the quickest: ~2 min)
    python run_demo.py --skip-ingest   # re-run matching, alerts and rendering on stored visits
"""
import argparse
import os
import subprocess
import sys
import time

import config

PY = sys.executable


def step(title, args):
    print(f"\n=== {title} ===", flush=True)
    t = time.time()
    subprocess.run([PY, *args], cwd=config.ROOT, check=True)
    print(f"--- {title}: {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", help="only this site")
    ap.add_argument("--skip-ingest", action="store_true")
    ap.add_argument("--workers", default=str(max(1, (os.cpu_count() or 4) // 2)))
    args = ap.parse_args()

    if not os.path.exists(os.path.join(config.ROOT, "videos", "store", "cameras.json")) and \
            os.path.isdir(os.path.join(config.ROOT, "videos", "raw", "mnnit", "Dataset")):
        step("Prepare store cameras", ["-m", "scripts.prepare_videos"])
    if not args.skip_ingest:
        step("Fresh database", ["setup_db.py", "--reset"])
        step("Ingest (YOLO + BoT-SORT + OSNet)", ["ingest.py", *(["--site", args.site] if args.site else ["--all"]),
                                                  "--workers", args.workers])
    else:  # keep visits, forget identities, so matching runs again from scratch
        from db import get_db

        db = get_db()
        db.tracklets.update_many({}, {"$set": {"globalId": None}, "$unset": {"matchScore": "", "matchedFrom": ""}})
        for name in ("identities", "transitions", "camera_links", "counters", "alerts", "meta"):
            db[name].delete_many({})
    step("Cross-camera matching (MongoDB $vectorSearch)", ["matcher.py", "--once"])
    step("Alerts", ["alerts.py", "--once"])
    step("Render video walls", ["render.py", *(["--site", args.site] if args.site else [])])
    print("\nDone. Start the dashboard with:\n    streamlit run dashboard.py\n")


if __name__ == "__main__":
    main()
