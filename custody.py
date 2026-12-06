"""Object custody: who left an object, was it left unattended, and who took it.

Pure logic (no video, no database), fed one processed frame at a time by ingest.py, so it is unit-tested
in test_custody.py.

  placed     an object (bag, laptop, phone...) stays still for OBJ_STATIONARY_SEC.
             owner = the person closest to it when it first appeared (None if it was already there).
  unattended a placed object has had nobody near it for UNATTENDED_SEC            -> event once
  removed    a placed object disappears and its spot is visible again (nobody standing in front)
             for OBJ_LOST_SEC. taker = the last person seen near it.              -> event once
             taker != owner  -> "taken by someone else" (the theft signal)

Detectors flicker and people stand in front of bags, so a "lost" object only counts as removed once
its spot has been clear for a while, and a new detection at the same spot is treated as the same object.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta


def center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def box_gap(a, b):
    """Shortest distance between two boxes in pixels (0 if they touch or overlap)."""
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return (dx * dx + dy * dy) ** 0.5


@dataclass
class TrackedObject:
    key: int                      # first object track id; stays the same across re-detections
    label: str
    box: list
    first_ts: datetime
    last_seen: datetime
    anchor: tuple                 # centre when it became still
    still_since: datetime
    owner: int | None = None
    placed: bool = False
    placed_ts: datetime | None = None
    last_near_ts: datetime | None = None
    last_near_person: int | None = None
    clear_since: datetime | None = None   # spot visible with nobody near, while the object is unseen
    unattended_sent: bool = False
    done: bool = False
    frames_placed: int = 0        # processed frames since it was placed
    hits_placed: int = 0          # ... in which it was actually detected
    frames_at_seen: int = 0       # frames_placed when it was last detected
    track_ids: set = field(default_factory=set)


class CustodyWatcher:
    def __init__(self, frame_w, *, stationary_sec, stationary_frac, near_frac, unattended_sec, lost_sec,
                 min_hit_ratio=0.6):
        self.frame_w = float(frame_w)
        self.stationary_sec = stationary_sec
        self.still_px = stationary_frac * frame_w
        self.near_px = near_frac * frame_w
        self.unattended_sec = unattended_sec
        self.lost_sec = lost_sec
        self.min_hit_ratio = min_hit_ratio  # flickering (far / doubtful) objects never count as "removed"
        self.objects: dict[int, TrackedObject] = {}
        self._by_track: dict[int, int] = {}

    # ------------------------------------------------------------------ helpers
    def _nearest_person(self, box, persons):
        best, best_d = None, None
        for pid, pbox in persons:
            d = box_gap(box, pbox)
            if d <= self.near_px and (best_d is None or d < best_d):
                best, best_d = pid, d
        return best

    def _match_existing(self, tid, label, box):
        if tid in self._by_track:
            return self.objects[self._by_track[tid]]
        cx, cy = center(box)
        for obj in self.objects.values():  # same label at the same spot -> same object, new track id
            if obj.done or obj.label != label:
                continue
            ax, ay = center(obj.box)
            if ((cx - ax) ** 2 + (cy - ay) ** 2) ** 0.5 <= self.still_px:
                self._by_track[tid] = obj.key
                obj.track_ids.add(tid)
                return obj
        return None

    # ------------------------------------------------------------------ main step
    def update(self, ts, objects, persons):
        """objects: [(track_id, label, box)], persons: [(track_id, box)]. Returns a list of event dicts."""
        events = []
        seen = set()
        for tid, label, box in objects:
            obj = self._match_existing(tid, label, box)
            if obj is None:
                obj = TrackedObject(key=tid, label=label, box=list(box), first_ts=ts, last_seen=ts,
                                    anchor=center(box), still_since=ts,
                                    owner=self._nearest_person(box, persons), track_ids={tid})
                self.objects[tid] = obj
                self._by_track[tid] = tid
            if obj.done:
                continue
            seen.add(obj.key)
            c = center(box)
            if ((c[0] - obj.anchor[0]) ** 2 + (c[1] - obj.anchor[1]) ** 2) ** 0.5 > self.still_px:
                carrier = self._nearest_person(box, persons)
                if obj.placed and carrier is not None:
                    # a placed object starts moving next to someone: it was picked up and carried off
                    if carrier != obj.owner:  # the owner taking their own bag back is not an event
                        events.append(self._event("removed", obj, ts, taker=carrier))
                    obj.placed, obj.placed_ts, obj.unattended_sent = False, None, False
                    obj.frames_placed = obj.hits_placed = obj.frames_at_seen = 0
                    obj.last_near_ts = obj.last_near_person = None
                    obj.owner = carrier                     # whoever carries it now "has" it
                elif not obj.placed and obj.owner is None:
                    obj.owner = carrier
                obj.anchor, obj.still_since = c, ts         # it moved (being carried) -> restart
            obj.box, obj.last_seen, obj.clear_since = list(box), ts, None
            if not obj.placed and (ts - obj.still_since).total_seconds() >= self.stationary_sec:
                obj.placed, obj.placed_ts = True, ts

        for obj in self.objects.values():
            if obj.done or not obj.placed:
                continue
            visible = obj.key in seen
            near = self._nearest_person(obj.box, persons)
            if not (near is not None and not visible):  # occluded frames don't count against it
                obj.frames_placed += 1
                obj.hits_placed += visible
            if visible:
                obj.frames_at_seen = obj.frames_placed
            # judged on the frames up to its last detection, so the gap after a real removal doesn't count
            reliable = obj.hits_placed >= self.min_hit_ratio * max(obj.frames_at_seen, 1)
            if near is not None:
                obj.last_near_ts, obj.last_near_person = ts, near
            # unattended
            if not obj.unattended_sent and visible:
                ref = obj.last_near_ts or obj.placed_ts
                if near is None and (ts - ref).total_seconds() >= self.unattended_sec:
                    obj.unattended_sent = True
                    events.append(self._event("unattended", obj, ts))
            # removed: unseen, and its spot has been clear of people for lost_sec
            if not visible:
                if near is not None:
                    obj.clear_since = None
                elif obj.clear_since is None:
                    obj.clear_since = ts
                elif ((ts - obj.clear_since).total_seconds() >= self.lost_sec
                      and (ts - obj.last_seen).total_seconds() >= self.lost_sec):
                    if not reliable:
                        obj.clear_since = None  # never solidly seen -> no verdict, keep watching
                        continue
                    obj.done = True
                    # taker = whoever was next to it when it vanished
                    recent = obj.last_near_ts and obj.last_near_ts >= obj.last_seen - timedelta(seconds=2)
                    events.append(self._event("removed", obj, ts, taker=obj.last_near_person if recent else None))
        return events

    def _event(self, kind, obj, ts, taker=None):
        return {
            "type": kind, "label": obj.label, "objTrackId": int(obj.key), "box": [float(v) for v in obj.box],
            "ownerTrackId": None if obj.owner is None else int(obj.owner),
            "takerTrackId": None if taker is None else int(taker),
            "takenByOther": kind == "removed" and taker is not None and taker != obj.owner,
            "placedTs": obj.placed_ts, "lastSeenTs": obj.last_seen, "ts": ts,
            "dwellSec": round((obj.last_seen - (obj.placed_ts or obj.first_ts)).total_seconds(), 1),
        }

