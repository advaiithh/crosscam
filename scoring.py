"""Pure functions for spatio-temporal scoring (no database, easy to unit-test).

Idea: appearance (Re-ID embedding similarity) decides WHO it could be;
space-time (camera graph + learned transit times) vetoes the impossible and ranks the rest.
"""
import math
from datetime import timedelta


def link_is_learned(link, min_samples):
    return bool(link) and link.get("count", 0) >= min_samples and link.get("meanGap") is not None


def candidate_window(start_ts, link, *, max_gap, overlap, min_samples, min_std):
    """Return (lo, hi) bounds for a candidate tracklet's endTs.

    Unknown link  -> [start - max_gap, start + overlap]
    Learned link  -> [start - (mean + 3σ), start - max(mean - 3σ, -overlap)]
    """
    if link_is_learned(link, min_samples):
        mean = link["meanGap"]
        std = max(link.get("stdGap") or 0.0, min_std)
        hi_gap = mean + 3 * std
        lo_gap = max(mean - 3 * std, -overlap)
        return start_ts - timedelta(seconds=hi_gap), start_ts - timedelta(seconds=lo_gap)
    return start_ts - timedelta(seconds=max_gap), start_ts + timedelta(seconds=overlap)


def time_likelihood(gap_sec, link, *, max_gap, min_samples, min_std):
    """How plausible is a transit time of gap_sec seconds between two cameras (0..1)."""
    if link_is_learned(link, min_samples):
        std = max(link.get("stdGap") or 0.0, min_std)
        z = (gap_sec - link["meanGap"]) / std
        return math.exp(-0.5 * z * z)
    # Not learned yet: gentle linear decay, never fully vetoes.
    return max(0.3, 1.0 - 0.7 * max(gap_sec, 0.0) / max_gap)


def fuse(app_score, time_score, w_app):
    return w_app * app_score + (1.0 - w_app) * time_score


def choose_best(candidates, *, app_threshold, min_time_likelihood):
    """candidates: dicts with appScore, timeScore, fused. Returns best acceptable or None."""
    ok = [c for c in candidates
          if c["appScore"] >= app_threshold and c["timeScore"] >= min_time_likelihood]
    return max(ok, key=lambda c: c["fused"]) if ok else None
