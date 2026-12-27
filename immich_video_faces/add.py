"""Add matched faces to Immich through its official API (POST /api/faces, manual faces).

Dry run by default: nothing is sent unless --apply is given. Needs an API key with the `face.create` permission.
Every created face is logged to DATA_DIR/added.tsv so `undo` can remove exactly those.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from .candidates import select
from .config import api_key, data_dir, env_float, env_int, env_str, immich_url
from .store import load_added, load_known, load_people, load_results


def payload(c) -> dict:
    x1, y1, x2, y2 = c.box
    return {"assetId": c.asset_id, "personId": c.person, "imageWidth": c.width, "imageHeight": c.height,
            "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}


def post_face(url: str, key: str, body: dict) -> None:
    req = urllib.request.Request(f"{url}/api/faces", data=json.dumps(body).encode(), method="POST",
                                 headers={"x-api-key": key, "Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30).close()  # the API returns no face id; undo finds them via the DB


def run(apply: bool = False, test_one: bool = False) -> None:
    root = data_dir()
    people = load_people(root)
    known = {(p, a) for p, a, _t, _b in load_known(root)}
    cands, skipped = select(
        load_results(root), people, known, load_added(root),
        strong_distance=env_float("STRONG_DISTANCE", 0.4), min_windows=env_int("MIN_WINDOWS", 2),
        add_unnamed=env_str("ADD_UNNAMED", "0") == "1")
    print(f"to add: {len(cands)} (person, video) pairs; skipped: { {k: v for k, v in skipped.items() if v} }")
    if test_one and cands:
        cands = [min(cands, key=lambda c: c.distance)]
    if not apply:
        print("dry run: nothing sent. Re-run with --apply to add these faces.")
        return
    if not cands:
        return
    url, key = immich_url(), api_key()
    ok = failed = 0
    with open(root / "added.tsv", "a", encoding="utf-8") as log:
        for c in cands:
            try:
                post_face(url, key, payload(c))
            except urllib.error.HTTPError as ex:
                failed += 1
                print(f"HTTP {ex.code} for asset {c.asset_id}: {ex.read().decode(errors='replace')[:200]}")
                if ex.code in (401, 403):
                    raise SystemExit("API key rejected or missing the face.create permission")
                continue
            except urllib.error.URLError as ex:
                raise SystemExit(f"cannot reach Immich at {url}: {ex.reason}")
            log.write(f"{c.asset_id}\t{c.person}\tmanual\n")
            log.flush()
            ok += 1
    print(f"added: {ok}, failed: {failed}")
