"""Local HTML + TSV report: per person, photos/videos known to Immich plus videos found by the scan.

The report contains names and face crops. It is written to DATA_DIR/report/ and never uploaded anywhere.
All text from your library (names, file names) is HTML-escaped; links are only built for UUID asset ids.
"""
from __future__ import annotations

import base64
import html
import re
from collections import defaultdict

from .config import data_dir, env_float, public_url
from .store import load_known, load_people, load_results, load_videos
from .timeline import screen_seconds

UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def human_bytes(b: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if b < 1024 or unit == "GB":
            return f"{b:.0f} {unit}" if unit in ("B", "KB") else f"{b:.1f} {unit}"
        b /= 1024


def human_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60} min {sec % 60:02d} s" if sec >= 60 else f"{sec} s"


def build_rows(people, known, videos, results, weak_distance=0.45):
    photos = defaultdict(lambda: [0, 0])
    known_videos = defaultdict(set)
    for person, asset, typ, size in known:
        if typ == "IMAGE":
            photos[person][0] += 1
            photos[person][1] += size
        elif typ == "VIDEO":
            known_videos[person].add(asset)
    found = defaultdict(dict)  # person -> asset -> [times]
    dists = defaultdict(dict)
    interval = {}
    scanned = 0
    for r in results:
        if r.get("error"):
            continue
        scanned += 1
        interval[r["id"]] = r["interval"]
        for h in r["hits"]:
            found[h["person"]].setdefault(r["id"], []).append(h["t"])
            dists[h["person"]].setdefault(r["id"], []).append(h["distance"])

    def weak(p, v):  # a single frame and not a close match
        return len(set(found[p][v])) == 1 and min(dists[p][v]) > weak_distance

    rows = []
    for p in set(photos) | set(found) | set(known_videos):
        vids = {v: ts for v, ts in found.get(p, {}).items() if not weak(p, v)}
        all_videos = (set(vids) | known_videos[p]) & set(videos)
        name = people.get(p, ("", False))[0]
        rows.append({
            "id": p, "name": name or f"(unnamed {p[:4]})", "named": bool(name),
            "photos": photos[p][0], "photo_bytes": photos[p][1],
            "videos": len(all_videos), "immich_videos": len(known_videos[p] & set(videos)),
            "new": len(set(vids) - known_videos[p]), "screen": sum(screen_seconds(ts, interval[v]) for v, ts in vids.items()),
            "video_bytes": sum(videos[v]["bytes"] for v in all_videos),
            "weak": sum(1 for v in found.get(p, {}) if weak(p, v)), "vids": vids,
        })
    for r in rows:
        r["total_bytes"] = r["photo_bytes"] + r["video_bytes"]
    rows.sort(key=lambda r: (not r["named"], -(r["photos"] + r["videos"])))
    return rows, scanned


def _crop_img(root, vid, person) -> str:
    p = root / "crops" / f"{vid}_{person}.jpg"
    if not UUID.match(vid) or not p.exists():
        return ""
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(p.read_bytes()).decode()}" loading="lazy" alt="">'


CSS = """:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--ln:#e3e2dc;--ac:#1a7f5a;--kart:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#9a9a93;--ln:#2e2e2b;--ac:#4cc79a;--kart:#1f1f1d}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px 16px}
h1{font-size:24px;margin:0 0 4px}p.mut,small{color:var(--mut)}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:16px 0 32px}
th,td{padding:6px 10px;border-bottom:1px solid var(--ln);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}
th{color:var(--mut);font-weight:500;font-size:13px}.new{color:var(--ac);font-weight:600}
details{border-bottom:1px solid var(--ln);padding:10px 0}summary{cursor:pointer}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px;margin-top:10px}
.card{background:var(--kart);border:1px solid var(--ln);border-radius:8px;overflow:hidden;color:inherit;text-decoration:none;font-size:13px}
.card img{width:100%;height:150px;object-fit:cover;display:block}.card div{padding:6px 8px;word-break:break-all}"""


def render_html(rows, scanned, total_videos, videos, intervals, root, base_url) -> str:
    e = html.escape
    sections = []
    for r in rows:
        if not r["vids"] and r["photos"] < 10:
            continue  # keep the page small: unnamed people without videos stay in the TSV only
        cards = []
        for vid, ts in sorted(((v, t) for v, t in r["vids"].items() if v in videos), key=lambda kv: videos[kv[0]]["date"]):
            uniq = sorted(set(ts))
            stamps = ", ".join(f"{int(t) // 60}:{int(t) % 60:02d}" for t in uniq[:8]) + (" ..." if len(uniq) > 8 else "")
            inner = (f'{_crop_img(root, vid, r["id"])}<div>{e(videos[vid]["name"])}<br>'
                     f'<small>{e(videos[vid]["date"])} · {len(uniq)} frames · {e(stamps)}</small></div>')
            if UUID.match(vid):
                cards.append(f'<a class="card" href="{e(base_url + "/photos/" + vid, quote=True)}" target="_blank" rel="noopener">{inner}</a>')
            else:
                cards.append(f'<span class="card">{inner}</span>')
        sections.append(
            f'<details><summary><b>{e(r["name"])}</b> — {r["photos"]} photos, {r["videos"]} videos '
            f'(<span class="new">+{r["new"]} new</span>), on screen ~{human_time(r["screen"])}, {human_bytes(r["total_bytes"])}</summary>'
            f'<div class="cards">{"".join(cards) or "<i>Not found in videos.</i>"}</div></details>')
    table = "".join(
        f'<tr><td>{e(r["name"])}</td><td>{r["photos"]}</td><td>{r["videos"]}</td><td>{r["immich_videos"]}</td>'
        f'<td class="new">{"+" + str(r["new"]) if r["new"] else ""}</td><td>{human_time(r["screen"]) if r["screen"] else ""}</td>'
        f'<td>{human_bytes(r["photo_bytes"])}</td><td>{human_bytes(r["video_bytes"])}</td><td><b>{human_bytes(r["total_bytes"])}</b></td></tr>'
        for r in rows if r["named"])
    steps = "/".join(f"{x:g}" for x in sorted(set(intervals))) or "?"
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Video face scan</title><style>{CSS}</style><h1>Video face scan</h1>'
            f'<p class="mut">{scanned}/{total_videos} videos scanned · one frame every {e(steps)} s · '
            f'"new" = video Immich did not already link to this person · "on screen" = matching frames x interval (approximate)</p>'
            f'<div class="tw"><table><tr><th>Person</th><th>Photos</th><th>Videos</th><th>Known to Immich</th><th>New</th>'
            f'<th>On screen</th><th>Photo size</th><th>Video size</th><th>Total</th></tr>{table}</table></div>'
            f'<h2>Videos per person</h2>{"".join(sections)}</html>')


def run() -> None:
    root = data_dir()
    people, videos = load_people(root), load_videos(root)
    results = load_results(root)
    rows, scanned = build_rows(people, load_known(root), videos, results, env_float("WEAK_DISTANCE", 0.45))
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.tsv", "w", encoding="utf-8") as f:
        f.write("person\tphotos\tvideos\tknown_videos\tnew_videos\tscreen_s\tphoto_bytes\tvideo_bytes\ttotal_bytes\tweak_dropped\n")
        for r in rows:
            f.write(f'{r["name"]}\t{r["photos"]}\t{r["videos"]}\t{r["immich_videos"]}\t{r["new"]}\t{r["screen"]:.0f}\t'
                    f'{r["photo_bytes"]}\t{r["video_bytes"]}\t{r["total_bytes"]}\t{r["weak"]}\n')
    intervals = {r["interval"] for r in results if not r.get("error")}
    (out / "report.html").write_text(
        render_html(rows, scanned, len(videos), videos, intervals, root, public_url()), encoding="utf-8")
    print(f"{scanned}/{len(videos)} videos scanned -> {out}")
