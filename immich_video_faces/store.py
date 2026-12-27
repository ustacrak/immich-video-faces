"""Readers for the files under DATA_DIR."""
from __future__ import annotations

import json
from pathlib import Path


def _rows(path: Path, cols: int):
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= cols:
                yield parts


def load_people(root: Path) -> dict[str, tuple[str, bool]]:
    return {p[0]: (p[1], p[2] == "t") for p in _rows(root / "export" / "people.tsv", 3)}


def load_known(root: Path) -> list[tuple[str, str, str, int]]:
    """(person, asset, IMAGE|VIDEO, bytes)"""
    return [(p[0], p[1], p[2], int(p[3] or 0)) for p in _rows(root / "export" / "known.tsv", 4)]


def load_videos(root: Path) -> dict[str, dict]:
    out = {}
    for p in _rows(root / "export" / "videos.tsv", 6):
        out[p[0]] = {"name": p[3], "bytes": int(p[4] or 0), "date": p[5][:10]}
    return out


def load_results(root: Path) -> list[dict]:
    res = []
    for f in sorted((root / "results").glob("*.json")):
        try:
            res.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return res


def load_added(root: Path) -> set[tuple[str, str]]:
    """{(person, asset)} already added by this tool."""
    return {(p[1], p[0]) for p in _rows(root / "added.tsv", 3)}
