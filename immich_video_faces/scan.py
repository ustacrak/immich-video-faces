"""Scan videos frame by frame and match faces against people already named in Immich.

Must run inside the Immich machine-learning image (see docker-compose.yml): it imports Immich's own detection /
alignment helpers and uses the buffalo_l ONNX models from Immich's model cache, so the embeddings are directly
comparable with the ones stored in the database. Nothing is sent over the network.
Writes DATA_DIR/results/<assetId>.json per video (existing ones are skipped, so it resumes) and best-match
face crops to DATA_DIR/crops/ (used only by the local report).
"""
from __future__ import annotations

import json
import os
import re
import time

from .config import data_dir, env_float, env_int, env_str
from .matching import load_reference, nearest_person
from .timeline import parse_duration_ms, sample_times

UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def temperature():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except OSError:
        return None


def run() -> None:
    # heavy imports only here, so the rest of the package (and the tests) work without OpenCV / onnxruntime
    import cv2
    import numpy as np
    import onnxruntime as ort
    from immich_ml.models.facial_recognition._ops import DET_SIZE, align_face, decode_scrfd, nms
    from immich_ml.models.transforms import letterbox, normalize

    interval = env_float("SCAN_INTERVAL", 4)
    min_score = env_float("MIN_FACE_SCORE", 0.7)  # Immich default
    max_distance = env_float("MAX_DISTANCE", 0.5)  # Immich default
    pause_temp = env_float("PAUSE_ABOVE_TEMP_C", 0)  # 0 = never pause
    threads = env_int("THREADS", 2)
    model = env_str("MODEL_DIR", "/cache/facial-recognition/buffalo_l")
    one_shot = env_str("ONE_SHOT", "1") == "1"
    root = data_dir()
    cv2.setNumThreads(1)

    def session(path):
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

    det, rec = session(f"{model}/detection/model.onnx"), session(f"{model}/recognition/model.onnx")
    det_in, rec_in = det.get_inputs()[0].name, rec.get_inputs()[0].name
    ref, labels = load_reference(root / "export" / "faces.tsv")
    log(f"{len(ref)} reference faces, {len(set(labels))} people")

    def faces(rgb):
        """Same steps as Immich's FaceDetector + FaceRecognizer."""
        canvas, scale = letterbox(rgb, DET_SIZE)
        blob = normalize(canvas.astype(np.float32), mean=127.5, std=128).transpose(2, 0, 1)[None]
        scores, boxes, kps = decode_scrfd(det.run(None, {det_in: blob}), DET_SIZE)
        keep = scores >= min_score
        scores, boxes, kps = scores[keep], boxes[keep] / scale, kps[keep] / scale
        if len(scores) == 0:
            return []
        k = nms(boxes, scores)
        scores, boxes, kps = scores[k], boxes[k], kps[k].reshape(-1, 5, 2)
        crops = np.stack([align_face(rgb, kp).transpose(2, 0, 1) for kp in kps])
        emb = rec.run(None, {rec_in: normalize(crops, mean=127.5, std=127.5)})[0]
        return list(zip(boxes, scores, emb))

    def crop(rgb, box):
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = box
        m = 0.3 * max(x2 - x1, y2 - y1)
        x1, y1, x2, y2 = int(max(0, x1 - m)), int(max(0, y1 - m)), int(min(w, x2 + m)), int(min(h, y2 + m))
        c = cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2BGR)
        if c.shape[0] > 256:
            c = cv2.resize(c, (int(c.shape[1] * 256 / c.shape[0]), 256))
        return c

    def cool_down():
        t = temperature()
        if not pause_temp or t is None or t < pause_temp:
            return
        log(f"{t:.0f} C, waiting to cool down")
        while (t := temperature()) is not None and t >= pause_temp - 5:
            time.sleep(30)

    def scan_video(asset_id, path, duration_ms):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return {"error": "could not open file"}
        dur = duration_ms / 1000 if duration_ms else 0
        if not dur:
            dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
        hits, scanned, unmatched, best, size = [], 0, 0, {}, None
        for t in sample_times(dur, interval):
            cool_down()
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            scanned += 1
            size = [frame.shape[1], frame.shape[0]]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            for box, score, emb in faces(rgb):
                m = nearest_person(ref, labels, emb, max_distance)
                if m is None:
                    unmatched += 1
                    continue
                person, dist = m
                hits.append({"person": person, "t": round(float(t), 1), "distance": round(dist, 3),
                             "score": round(float(score), 3), "box": [int(v) for v in box]})
                if person not in best or dist < best[person][0]:
                    best[person] = (dist, crop(rgb, box))
        cap.release()
        (root / "crops").mkdir(exist_ok=True)
        for person, (_, img) in best.items():
            cv2.imwrite(str(root / "crops" / f"{asset_id}_{person}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return {"duration": round(dur, 1), "interval": interval, "frames_scanned": scanned, "frame_size": size,
                "unmatched_faces": unmatched, "hits": hits}

    videos = []
    with open(root / "export" / "videos.tsv", encoding="utf-8") as f:
        for line in f:
            vid, path, dur, name, _size, _created = line.rstrip("\n").split("\t")
            if UUID.match(vid):
                videos.append((vid, path, parse_duration_ms(dur), name))
    (root / "results").mkdir(exist_ok=True)
    videos.sort(key=lambda v: v[2])  # short videos first: results accumulate early
    todo = [v for v in videos if not (root / "results" / f"{v[0]}.json").exists()]
    missing = sum(1 for v in videos[:50] if not os.path.exists(v[1]))
    if videos and missing > len(videos[:50]) // 2:
        log("WARNING: most video paths do not exist inside the container; check LIBRARY_HOST_PATH / LIBRARY_CONTAINER_PATH")
    log(f"{len(videos)} videos, {len(todo)} to scan")
    for n, (vid, path, dur, name) in enumerate(todo, 1):
        start = time.time()
        try:
            r = scan_video(vid, path, dur)
        except Exception as ex:  # one broken file must not stop the run
            r = {"error": repr(ex)[:200]}
        r.update(id=vid, name=name, path=path, seconds=round(time.time() - start, 1))
        tmp = root / "results" / f"{vid}.json.tmp"
        tmp.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, root / "results" / f"{vid}.json")
        people = len({h["person"] for h in r.get("hits", [])})
        log(f"[{n}/{len(todo)}] {people} people, {r.get('frames_scanned', 0)} frames, {r['seconds']} s {r.get('error', '')}")
    log("done")
    if not one_shot:
        while True:  # keep a restart=unless-stopped container from looping
            time.sleep(86400)
