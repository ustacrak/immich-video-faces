"""Command line entry: python -m immich_video_faces <export|scan|add|undo|report>"""
from __future__ import annotations

import argparse

from .config import load_dotenv


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="immich_video_faces", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export", help="read-only dump of people, faces and videos from the Immich database")
    sub.add_parser("scan", help="scan videos (run inside the Immich ML image via docker compose)")
    a = sub.add_parser("add", help="add matched faces to Immich (dry run unless --apply)")
    a.add_argument("--apply", action="store_true", help="really write to Immich")
    a.add_argument("--test-one", action="store_true", help="with --apply: add only the single strongest match")
    u = sub.add_parser("undo", help="remove the faces this tool added (dry run unless --apply)")
    u.add_argument("--apply", action="store_true")
    sub.add_parser("report", help="build the local HTML/TSV report")
    args = ap.parse_args(argv)
    if args.cmd == "export":
        from . import export
        export.run()
    elif args.cmd == "scan":
        from . import scan
        scan.run()
    elif args.cmd == "add":
        from . import add
        add.run(apply=args.apply, test_one=args.test_one)
    elif args.cmd == "undo":
        from . import undo
        undo.run(apply=args.apply)
    else:
        from . import report
        report.run()
