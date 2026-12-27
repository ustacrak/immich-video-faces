"""Dump what the scan needs from Immich's database (read-only) into DATA_DIR/export/*.tsv.

Written against the Immich v3.2.0 schema (person/asset_face use "personGroupId"). Other versions may differ.
The files contain face embeddings, person names and file names: personal and biometric data, keep them private.
"""
from __future__ import annotations

import os

from .config import data_dir
from .db import query

CLEAN = r"regexp_replace(coalesce({col}, ''), '[\t\r\n]', ' ', 'g')"

QUERIES = {
    "videos.tsv": """
        select a.id, a."originalPath", coalesce(a.duration::text, '0'), %s,
               coalesce(e."fileSizeInByte", 0), a."fileCreatedAt"
        from asset a left join asset_exif e on e."assetId" = a.id
        where a.type = 'VIDEO' and a."deletedAt" is null and a.visibility <> 'hidden'
    """ % CLEAN.format(col='a."originalFileName"'),
    "people.tsv": """
        select p."personGroupId", %s, p."isHidden" from person p
    """ % CLEAN.format(col="p.name"),
    "faces.tsv": """
        select f."personGroupId", s.embedding
        from asset_face f join face_search s on s."faceId" = f.id join asset a on a.id = f."assetId"
        where f."personGroupId" is not null and f."deletedAt" is null and f."isVisible" and a."deletedAt" is null
    """,
    # which photos/videos each person is already known in (for the report and to avoid duplicate faces)
    "known.tsv": """
        select f."personGroupId", a.id, a.type, coalesce(e."fileSizeInByte", 0)
        from (select distinct "personGroupId", "assetId" from asset_face
              where "personGroupId" is not null and "deletedAt" is null and "isVisible") f
        join asset a on a.id = f."assetId" left join asset_exif e on e."assetId" = a.id
        where a."deletedAt" is null and a.visibility <> 'hidden'
    """,
}


def run() -> None:
    out = data_dir() / "export"
    out.mkdir(parents=True, exist_ok=True)
    for name, sql in QUERIES.items():
        rows = query(" ".join(sql.split()))
        tmp = out / (name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write("\t".join(r) + "\n")
        os.replace(tmp, out / name)
        print(f"{name}: {len(rows)} rows")
    (out / "faces.npz").unlink(missing_ok=True)  # embedding cache is rebuilt on next scan
