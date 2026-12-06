"""Unit tests for object custody (left behind / unattended / taken by someone else)."""
from datetime import datetime, timedelta, timezone

from custody import CustodyWatcher, box_gap

T0 = datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc)
FPS = 10  # processed frames per second in these tests
BAG = [300, 400, 340, 440]
NEAR_BAG = [250, 250, 320, 450]     # a person standing right next to the bag
FAR = [900, 250, 960, 450]          # a person on the other side of the frame


def watcher():
    return CustodyWatcher(1000, stationary_sec=3, stationary_frac=0.04, near_frac=0.12,
                          unattended_sec=10, lost_sec=3, min_hit_ratio=0.6)


def run(w, seconds, objects, persons, start):
    """Feed `seconds` of identical frames. objects/persons may be callables of the frame index."""
    events = []
    for i in range(int(seconds * FPS)):
        ts = start + timedelta(seconds=i / FPS)
        o = objects(i) if callable(objects) else objects
        p = persons(i) if callable(persons) else persons
        events += w.update(ts, o, p)
    return events, start + timedelta(seconds=seconds)


def test_box_gap():
    assert box_gap([0, 0, 10, 10], [5, 5, 20, 20]) == 0
    assert box_gap([0, 0, 10, 10], [13, 14, 20, 20]) == 5.0


def test_owner_leaves_bag_then_unattended():
    w = watcher()
    ev, t = run(w, 4, [(7, "backpack", BAG)], [(1, NEAR_BAG)], T0)          # owner puts the bag down
    assert ev == []
    ev, t = run(w, 12, [(7, "backpack", BAG)], [(1, FAR)], t)                 # owner walks away
    assert [e["type"] for e in ev] == ["unattended"]
    assert ev[0]["ownerTrackId"] == 1


def test_stranger_carries_bag_away_is_taken_by_other():
    w = watcher()
    _, t = run(w, 4, [(7, "backpack", BAG)], [(1, NEAR_BAG)], T0)
    _, t = run(w, 5, [(7, "backpack", BAG)], [(1, FAR)], t)
    # stranger (track 2) walks up, then the bag moves with them
    moving = lambda i: [(7, "backpack", [BAG[0] + 10 * i, BAG[1], BAG[2] + 10 * i, BAG[3]])]  # noqa: E731
    with_bag = lambda i: [(2, [NEAR_BAG[0] + 10 * i, 250, NEAR_BAG[2] + 10 * i, 450]), (1, FAR)]  # noqa: E731
    ev, _ = run(w, 2, moving, with_bag, t)
    taken = [e for e in ev if e["type"] == "removed"]
    assert len(taken) == 1 and taken[0]["takerTrackId"] == 2 and taken[0]["ownerTrackId"] == 1
    assert taken[0]["takenByOther"] is True


def test_owner_picking_up_own_bag_is_not_an_event():
    w = watcher()
    _, t = run(w, 4, [(7, "backpack", BAG)], [(1, NEAR_BAG)], T0)
    moving = lambda i: [(7, "backpack", [BAG[0] + 10 * i, BAG[1], BAG[2] + 10 * i, BAG[3]])]  # noqa: E731
    owner = lambda i: [(1, [NEAR_BAG[0] + 10 * i, 250, NEAR_BAG[2] + 10 * i, 450])]  # noqa: E731
    ev, _ = run(w, 2, moving, owner, t)
    assert ev == []


def test_bag_vanishes_after_stranger_stood_over_it():
    w = watcher()
    _, t = run(w, 4, [(7, "backpack", BAG)], [], T0)                        # already there, no owner
    _, t = run(w, 1, [], [(5, NEAR_BAG)], t)                                 # stranger occludes it
    ev, _ = run(w, 5, [], [(5, FAR)], t)                                     # stranger leaves, bag gone
    assert [e["type"] for e in ev] == ["removed"]
    assert ev[0]["takerTrackId"] == 5 and ev[0]["ownerTrackId"] is None and ev[0]["takenByOther"]


def test_occluded_bag_that_is_still_there_is_not_removed():
    w = watcher()
    _, t = run(w, 4, [(7, "backpack", BAG)], [], T0)
    _, t = run(w, 6, [], [(5, NEAR_BAG)], t)                                 # someone stands in front 6 s
    ev, _ = run(w, 5, [(9, "backpack", BAG)], [(5, FAR)], t)                 # visible again (new track id)
    assert all(e["type"] != "removed" for e in ev)


def test_flickering_detection_never_counts_as_removed():
    w = watcher()
    flicker = lambda i: [(7, "backpack", BAG)] if i % 3 == 0 else []  # noqa: E731  # seen 1 frame in 3
    _, t = run(w, 8, flicker, [], T0)
    _, t = run(w, 1, flicker, [(5, NEAR_BAG)], t)
    ev, _ = run(w, 8, [], [(5, FAR)], t)
    assert all(e["type"] != "removed" for e in ev)
