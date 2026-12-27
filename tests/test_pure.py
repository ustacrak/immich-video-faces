"""Tests with made-up vectors and data only. No Immich, no models, no network (except a local stub server)."""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

from immich_video_faces import add, db, report, undo
from immich_video_faces.candidates import select
from immich_video_faces.config import load_dotenv
from immich_video_faces.matching import load_reference, nearest_person, normalize_rows
from immich_video_faces.timeline import distinct_windows, merge_hits, parse_duration_ms, sample_times, screen_seconds

A, B = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
V1, V2 = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


class Matching(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.a, self.b = rng.normal(size=512), rng.normal(size=512)
        self.ref = normalize_rows(np.stack([self.a, self.a + 0.05 * rng.normal(size=512), self.b]))
        self.labels = np.array([A, A, B])

    def test_nearest_person(self):
        p, d = nearest_person(self.ref, self.labels, self.b * 3, 0.5)  # scale must not matter
        self.assertEqual(p, B)
        self.assertLess(d, 1e-5)

    def test_rejects_stranger(self):
        stranger = np.random.default_rng(5).normal(size=512)
        self.assertIsNone(nearest_person(self.ref, self.labels, stranger, 0.5))

    def test_load_reference_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            tsv = Path(d) / "faces.tsv"
            tsv.write_text(f"{A}\t{json.dumps(list(self.a))}\n{B}\t{json.dumps(list(self.b))}\n")
            e, lab = load_reference(tsv)
            self.assertEqual(e.shape, (2, 512))
            self.assertAlmostEqual(float(np.linalg.norm(e[0])), 1.0, places=5)
            self.assertTrue(tsv.with_suffix(".npz").exists())
            e2, lab2 = load_reference(tsv)  # from cache
            self.assertTrue(np.allclose(e, e2) and list(lab) == list(lab2))


class Timeline(unittest.TestCase):
    def test_duration(self):
        self.assertEqual(parse_duration_ms("12500"), 12500)
        self.assertEqual(parse_duration_ms("0:01:02.500"), 62500)
        self.assertEqual(parse_duration_ms(""), 0)
        self.assertEqual(parse_duration_ms("junk"), 0)

    def test_sample_times(self):
        self.assertEqual(sample_times(10, 4), [0.0, 4.0, 8.0])
        self.assertEqual(sample_times(3, 4), [0.0, 1.5])  # short video: start + middle

    def test_merge_and_screen_time(self):
        self.assertEqual(merge_hits([0, 4, 8, 20, 24], 4), [(0, 12), (20, 28)])
        self.assertEqual(merge_hits([8, 0, 4, 4], 4), [(0, 12)])
        self.assertEqual(screen_seconds([0, 4, 4, 20], 4), 12)
        self.assertEqual(merge_hits([], 4), [])

    def test_windows(self):
        self.assertEqual(distinct_windows([0.0, 1.0, 1.9]), 1)
        self.assertEqual(distinct_windows([0.0, 4.0]), 2)


def result(vid, hits, size=(1920, 1080)):
    return {"id": vid, "name": "x.mp4", "interval": 4, "frame_size": list(size) if size else None, "hits": hits}


def hit(person, t, dist, box=(10, 10, 110, 110)):
    return {"person": person, "t": t, "distance": dist, "score": 0.9, "box": list(box)}


class Candidates(unittest.TestCase):
    people = {A: ("Ann", False), B: ("", False), "h": ("Hidden", True)}

    def sel(self, results, known=(), added=(), **kw):
        return select(results, self.people, set(known), set(added), **kw)

    def test_two_windows_accepted(self):
        c, s = self.sel([result(V1, [hit(A, 0, 0.45), hit(A, 4, 0.48)])])
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0].distance, 0.45)

    def test_single_weak_rejected_single_strong_accepted(self):
        c, s = self.sel([result(V1, [hit(A, 0, 0.45)])])
        self.assertEqual((len(c), s["weak"]), (0, 1))
        c, s = self.sel([result(V1, [hit(A, 0, 0.30)])])
        self.assertEqual(len(c), 1)

    def test_skip_reasons(self):
        two = lambda p: [hit(p, 0, 0.3), hit(p, 4, 0.3)]
        c, s = self.sel([result(V1, two("h")), result(V2, two(B)), result("v3", two(A)), result("v4", two("zz"))],
                        known={(A, "v3")})
        self.assertEqual(c, [])
        self.assertEqual((s["hidden person"], s["unnamed person"], s["already known to Immich"], s["unknown person"]), (1, 1, 1, 1))
        c, s = self.sel([result(V1, two(A))], added={(A, V1)})
        self.assertEqual((c, s["already added"]), ([], 1))

    def test_unnamed_opt_in(self):
        c, _ = self.sel([result(V1, [hit(B, 0, 0.3), hit(B, 4, 0.3)])], add_unnamed=True)
        self.assertEqual(len(c), 1)

    def test_box_clamped_and_missing_size(self):
        c, _ = self.sel([result(V1, [hit(A, 0, 0.3, (-5, -5, 5000, 2000))])])
        self.assertEqual(c[0].box, (0, 0, 1920, 1080))
        c, s = self.sel([result(V1, [hit(A, 0, 0.3)], size=None)])
        self.assertEqual((c, s["no frame size"]), ([], 1))
        c, s = self.sel([result(V1, [hit(A, 0, 0.3, (3000, 10, 3100, 50))])])
        self.assertEqual((c, s["bad box"]), ([], 1))

    def test_error_results_ignored(self):
        self.assertEqual(self.sel([{"id": V1, "error": "x"}])[0], [])


class Report(unittest.TestCase):
    def test_rows_and_escaping(self):
        evil = '<script>alert(1)</script>"&'
        people = {A: (evil, False)}
        videos = {V1: {"name": evil + ".mp4", "bytes": 1000, "date": "2026-01-01"},
                  V2: {"name": "known.mp4", "bytes": 500, "date": "2026-01-02"}}
        known = [(A, "p1", "IMAGE", 100), (A, V2, "VIDEO", 500)]
        results = [result(V1, [hit(A, 0, 0.3), hit(A, 4, 0.3)])]
        rows, scanned = report.build_rows(people, known, videos, results)
        r = rows[0]
        self.assertEqual((r["photos"], r["videos"], r["new"], r["screen"], r["total_bytes"]), (1, 2, 1, 8, 1600))
        with tempfile.TemporaryDirectory() as d:
            out = report.render_html(rows, scanned, 2, videos, {4}, Path(d), 'http://h"><x')
        self.assertNotIn("<script>", out)
        self.assertNotIn('"><x', out)
        self.assertIn("&lt;script&gt;", out)

    def test_weak_dropped(self):
        rows, _ = report.build_rows({A: ("Ann", False)}, [], {V1: {"name": "a", "bytes": 1, "date": "d"}},
                                    [result(V1, [hit(A, 0, 0.49)])])
        self.assertEqual((rows[0]["videos"], rows[0]["weak"]), (0, 1))

    def test_human(self):
        self.assertEqual(report.human_bytes(1536), "2 KB")
        self.assertEqual(report.human_time(125), "2 min 05 s")


class Db(unittest.TestCase):
    def test_only_select(self):
        with self.assertRaises(ValueError):
            db.query("delete from asset")
        with self.assertRaises(ValueError):
            db.query("update person set name = ''")

    def test_command_and_readonly_env(self):
        with mock.patch("subprocess.run") as run:
            run.return_value = mock.Mock(returncode=0, stdout="a\tb\nc\td\n", stderr="")
            rows = db.query("select 1")
        cmd, kw = run.call_args[0][0], run.call_args[1]
        self.assertEqual(rows, [["a", "b"], ["c", "d"]])
        self.assertIn("-At", cmd)
        self.assertEqual(kw["env"]["PGOPTIONS"], "-c default_transaction_read_only=on")
        self.assertIn("PGOPTIONS=-c default_transaction_read_only=on", cmd)  # also inside the docker exec


class Stub(BaseHTTPRequestHandler):
    seen = []

    def _do(self):
        n = int(self.headers.get("content-length") or 0)
        Stub.seen.append((self.command, self.path, self.headers.get("x-api-key"), json.loads(self.rfile.read(n) or b"{}")))
        self.send_response(201 if self.command == "POST" else 200)
        self.end_headers()

    do_POST = do_DELETE = _do

    def log_message(self, *a):
        pass


class ApiFlow(unittest.TestCase):
    """add / undo against a local stub HTTP server and a fake database."""

    def setUp(self):
        Stub.seen = []
        self.srv = HTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "export").mkdir()
        (root / "results").mkdir()
        (root / "export" / "people.tsv").write_text(f"{A}\tAnn\tf\n")
        (root / "export" / "known.tsv").write_text("")
        (root / "results" / f"{V1}.json").write_text(json.dumps(result(V1, [hit(A, 0, 0.3), hit(A, 4, 0.3)])))
        self.env = mock.patch.dict(os.environ, {"DATA_DIR": str(root), "IMMICH_URL": f"http://127.0.0.1:{self.srv.server_port}",
                                                "IMMICH_API_KEY": "SECRET-KEY"})
        self.env.start()
        self.root = root

    def tearDown(self):
        self.env.stop()
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def test_dry_run_sends_nothing(self):
        add.run(apply=False)
        self.assertEqual(Stub.seen, [])
        self.assertFalse((self.root / "added.tsv").exists())

    def test_apply_then_undo(self):
        add.run(apply=True)
        self.assertEqual(len(Stub.seen), 1)
        method, path, key, body = Stub.seen[0]
        self.assertEqual((method, path, key), ("POST", "/api/faces", "SECRET-KEY"))
        self.assertEqual(body, {"assetId": V1, "personId": A, "imageWidth": 1920, "imageHeight": 1080,
                                "x": 10, "y": 10, "width": 100, "height": 100})
        self.assertEqual((self.root / "added.tsv").read_text(), f"{V1}\t{A}\tmanual\n")
        add.run(apply=True)  # second run adds nothing
        self.assertEqual(len(Stub.seen), 1)

        rows = [["face-1", V1, A], ["face-2", V2, A]]  # face-2 was not added by us
        with mock.patch("immich_video_faces.undo.query", return_value=rows):
            undo.run(apply=False)
            self.assertEqual(len(Stub.seen), 1)
            undo.run(apply=True)
        self.assertEqual(Stub.seen[1][:2], ("DELETE", "/api/faces/face-1"))
        self.assertEqual(len(Stub.seen), 2)
        self.assertTrue((self.root / "added.tsv.undone").exists())

    def test_key_never_printed(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            add.run(apply=True)
        self.assertNotIn("SECRET-KEY", buf.getvalue())


class Dotenv(unittest.TestCase):
    def test_parse_no_override(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KEEP": "real"}):
            p = Path(d) / ".env"
            p.write_text('# c\nNEWVAR="quoted value"\nKEEP=file\nBAD LINE\n')
            os.environ.pop("NEWVAR", None)
            load_dotenv(p)
            self.assertEqual((os.environ["NEWVAR"], os.environ["KEEP"]), ("quoted value", "real"))
            os.environ.pop("NEWVAR", None)


if __name__ == "__main__":
    unittest.main()
