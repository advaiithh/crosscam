"""Unit tests for the spatio-temporal logic.  Run:  python -m pytest -q   (or python test_scoring.py)"""
from datetime import datetime, timedelta, timezone

import scoring

T = datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc)
KW = dict(max_gap=120, min_samples=3, min_std=2.0)
LEARNED = {"meanGap": 30.0, "stdGap": 5.0, "count": 10}


def test_window_unknown_link():
    lo, hi = scoring.candidate_window(T, None, overlap=2, **KW)
    assert lo == T - timedelta(seconds=120) and hi == T + timedelta(seconds=2)


def test_window_learned_link_is_tighter():
    lo, hi = scoring.candidate_window(T, LEARNED, overlap=2, **KW)
    assert lo == T - timedelta(seconds=45) and hi == T - timedelta(seconds=15)


def test_window_ignores_link_with_too_few_samples():
    lo, _ = scoring.candidate_window(T, {**LEARNED, "count": 1}, overlap=2, **KW)
    assert lo == T - timedelta(seconds=120)


def test_time_likelihood_peaks_at_learned_mean():
    assert scoring.time_likelihood(30, LEARNED, **KW) == 1.0
    assert scoring.time_likelihood(45, LEARNED, **KW) < 0.02  # 3 sigma away


def test_time_likelihood_unknown_never_vetoes():
    assert scoring.time_likelihood(0, None, **KW) == 1.0
    assert scoring.time_likelihood(500, None, **KW) == 0.3


def test_choose_best_respects_threshold_and_veto():
    cands = [
        {"id": "a", "appScore": 0.95, "timeScore": 0.01, "fused": 0.9},   # impossible transit time
        {"id": "b", "appScore": 0.85, "timeScore": 0.9, "fused": scoring.fuse(0.85, 0.9, 0.8)},
        {"id": "c", "appScore": 0.70, "timeScore": 1.0, "fused": scoring.fuse(0.70, 1.0, 0.8)},  # looks different
    ]
    best = scoring.choose_best(cands, app_threshold=0.8, min_time_likelihood=0.05)
    assert best["id"] == "b"
    assert scoring.choose_best(cands[2:], app_threshold=0.8, min_time_likelihood=0.05) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
