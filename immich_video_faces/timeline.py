"""Pure helpers for frame times: sampling, merging hits into segments, screen time."""
from __future__ import annotations

import re


def parse_duration_ms(value: str) -> int:
    """Immich stores duration either as integer milliseconds or as 'H:MM:SS.fff'. Unknown -> 0."""
    value = (value or "").strip()
    if re.fullmatch(r"\d+", value):
        return int(value)
    m = re.fullmatch(r"(\d+):(\d{1,2}):(\d{1,2})(?:\.(\d+))?", value)
    if not m:
        return 0
    h, mi, s, frac = m.groups()
    ms = int((frac or "0").ljust(3, "0")[:3])
    return ((int(h) * 60 + int(mi)) * 60 + int(s)) * 1000 + ms


def sample_times(duration_s: float, interval: float) -> list[float]:
    """Seconds at which to grab frames; very short videos get one frame from the middle."""
    times = []
    t = 0.0
    end = max(duration_s - 0.1, 0.01)
    while t < end:
        times.append(round(t, 3))
        t += interval
    if duration_s < 2 * interval:
        times.append(duration_s / 2)
    return times


def distinct_windows(times: list[float], width: float = 2.0) -> int:
    """Number of different `width`-second windows containing a hit (a single lucky frame counts as 1)."""
    return len({int(t // width) for t in times})


def merge_hits(times: list[float], interval: float) -> list[tuple[float, float]]:
    """Join hits that are consecutive samples into (start, end) segments; end includes the sample's own interval."""
    ts = sorted(set(times))
    segments: list[list[float]] = []
    for t in ts:
        if segments and t - segments[-1][1] <= interval * 1.01:
            segments[-1][1] = t
        else:
            segments.append([t, t])
    return [(a, b + interval) for a, b in segments]


def screen_seconds(times: list[float], interval: float) -> float:
    """Approximate time on screen = number of distinct matching samples x sampling interval."""
    return len(set(times)) * interval
