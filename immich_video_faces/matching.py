"""Face-embedding matching (cosine distance), the same metric Immich uses for people recognition."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def normalize_rows(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def load_reference(tsv: Path) -> tuple[np.ndarray, np.ndarray]:
    """faces.tsv (personId <TAB> '[...]' embedding) -> (normalized matrix, labels). Uses an .npz cache when fresh."""
    cache = tsv.with_suffix(".npz")
    if cache.exists() and cache.stat().st_mtime >= tsv.stat().st_mtime:
        d = np.load(cache)
        return d["E"], d["labels"]
    labels, vecs = [], []
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            person, emb = line.rstrip("\n").split("\t")
            labels.append(person)
            vecs.append(np.array(json.loads(emb), dtype=np.float32))
    if not vecs:
        raise SystemExit("no reference faces: name some people in Immich first, then run `export`")
    e, lab = normalize_rows(np.stack(vecs)), np.array(labels)
    np.savez(cache, E=e, labels=lab)
    return e, lab


def nearest_person(ref: np.ndarray, labels: np.ndarray, emb: np.ndarray, max_distance: float):
    """Closest reference face of any person. Returns (person, distance) or None if farther than max_distance."""
    dist = 1 - ref @ normalize_rows(emb)
    i = int(np.argmin(dist))
    if dist[i] > max_distance:
        return None
    return str(labels[i]), float(dist[i])
