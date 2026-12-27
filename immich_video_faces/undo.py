"""Remove the faces this tool added (listed in DATA_DIR/added.tsv). Dry run unless --apply.

Only touches faces with sourceType 'manual' whose (asset, person) pair is in added.tsv. Needs `face.delete`.
Limitation: if you later drew a manual face for the same person on the same video yourself, it is removed too.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from .config import api_key, data_dir, immich_url
from .db import query

SQL = """select id, "assetId", "personGroupId" from asset_face where "sourceType" = 'manual' and "deletedAt" is null"""


def run(apply: bool = False) -> None:
    root = data_dir()
    log_file = root / "added.tsv"
    if not log_file.exists():
        print("nothing to undo (no added.tsv)")
        return
    pairs = {tuple(line.split("\t")[:2]) for line in log_file.read_text(encoding="utf-8").splitlines() if line}
    rows = query(SQL)
    todo = [(fid, aid, pid) for fid, aid, pid in rows if (aid, pid) in pairs]
    print(f"{len(todo)} manual faces match {len(pairs)} logged pairs")
    if not apply:
        print("dry run: nothing deleted. Re-run with --apply.")
        return
    url, key = immich_url(), api_key()
    left = set(pairs)
    for fid, aid, pid in todo:
        req = urllib.request.Request(f"{url}/api/faces/{fid}", data=json.dumps({"force": True}).encode(), method="DELETE",
                                     headers={"x-api-key": key, "Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=30).close()
        except urllib.error.HTTPError as ex:
            print(f"HTTP {ex.code} deleting a face; stopping (re-run to continue)")
            break
        except urllib.error.URLError as ex:
            print(f"cannot reach Immich: {ex.reason}; stopping")
            break
        left.discard((aid, pid))
    # pairs with no face in the DB any more are already gone; only keep the ones we failed to delete
    present = {(aid, pid) for _f, aid, pid in todo}
    remaining = left & present
    if remaining:
        log_file.write_text("".join(f"{a}\t{p}\tmanual\n" for a, p in sorted(remaining)), encoding="utf-8")
        print(f"{len(remaining)} faces still logged")
    else:
        log_file.rename(log_file.with_name("added.tsv.undone"))
        print("done; log renamed to added.tsv.undone")
