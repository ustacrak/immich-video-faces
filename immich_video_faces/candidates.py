"""Decide which (person, video) matches are safe enough to add to Immich. Pure logic, no I/O."""
from __future__ import annotations

from dataclasses import dataclass

from .timeline import distinct_windows

SKIP_REASONS = ("weak", "hidden person", "unnamed person", "unknown person", "already known to Immich",
                "already added", "no frame size", "bad box")


@dataclass
class Candidate:
    asset_id: str
    person: str
    t: float
    distance: float
    width: int
    height: int
    box: tuple[int, int, int, int]


def select(results, people, known_pairs, added_pairs, strong_distance=0.4, min_windows=2, add_unnamed=False):
    """results: parsed result JSON dicts. people: {id: (name, hidden)}. *_pairs: sets of (person, asset).

    Rule: a person in a video is added when seen in >= min_windows different 2-second windows, or once with
    distance <= strong_distance. Hidden people are never added (Immich users hide them on purpose).
    Returns (candidates, skipped_counts).
    """
    skipped = {r: 0 for r in SKIP_REASONS}
    out: list[Candidate] = []
    for r in results:
        if r.get("error") or not r.get("hits"):
            continue
        by_person: dict[str, list[dict]] = {}
        for h in r["hits"]:
            by_person.setdefault(h["person"], []).append(h)
        for person, hs in by_person.items():
            best = min(hs, key=lambda h: h["distance"])
            if person not in people:
                skipped["unknown person"] += 1
                continue
            name, hidden = people[person]
            if distinct_windows([h["t"] for h in hs]) < min_windows and best["distance"] > strong_distance:
                skipped["weak"] += 1
            elif hidden:
                skipped["hidden person"] += 1
            elif not name and not add_unnamed:
                skipped["unnamed person"] += 1
            elif (person, r["id"]) in known_pairs:
                skipped["already known to Immich"] += 1
            elif (person, r["id"]) in added_pairs:
                skipped["already added"] += 1
            elif not r.get("frame_size"):
                skipped["no frame size"] += 1
            else:
                w, h = r["frame_size"]
                x1, y1, x2, y2 = best["box"]
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    skipped["bad box"] += 1
                else:
                    out.append(Candidate(r["id"], person, best["t"], best["distance"], w, h, (x1, y1, x2, y2)))
    return out, skipped
