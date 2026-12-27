# immich-video-faces

Find the people you already named in Immich **inside your videos**, and add them back to Immich so a person's page and search also show videos. Everything runs on your own machine.

> Status: `export`, `scan` (three short videos), the `add` dry run and `report` were run against a real **Immich v3.2.0** on a Raspberry Pi 5. `add --apply` and `undo --apply` in this version were only tested against a stub server, so start with `--test-one`. This tool reads Immich's **internal database schema** and relies on Immich's own ML code, neither of which is a stable public API. Other versions may need changes. Back up your database before using `add`.

## Problem

Immich detects faces in photos, but for a video it only looks at one preview frame. A person who appears later in a clip is never found, so their video counts are too low and searching for them misses most videos.

## How it works

1. **export** - reads (read-only SQL) your named people, their existing face embeddings, and the video list from the Immich database into `data/export/`.
2. **scan** - runs in Immich's own machine-learning image (`docker compose run --rm scan`). Grabs one frame every few seconds from each video, detects faces and computes embeddings with the same `buffalo_l` models and code Immich uses, and compares them (cosine distance, Immich's default threshold 0.5) with the people you named. Results go to `data/results/`. Resumable.
3. **add** - for each (person, video) it picks the best frame and creates a *manual* face through Immich's official API (`POST /api/faces`). A person is added only if seen in at least 2 different 2-second windows, or once with a close match (distance <= 0.4). Hidden people are never added; people Immich already links to the video are skipped; unnamed people are skipped unless `ADD_UNNAMED=1`. **Dry run unless `--apply`.**
4. **report** - a local HTML/TSV report (per person: photos, videos, new videos found, approximate time on screen, size).
5. **undo** - removes exactly the faces `add` created.

Face data never leaves your machine: the only network traffic is to your own Immich server (`add`/`undo`), and the scan container needs no internet (the models come from Immich's model cache). See `immich_video_faces/add.py` and `undo.py`, the only modules that open connections.

## Privacy and responsible use

Face recognition produces **biometric data**. The exported files (`data/export/faces.tsv` contains face embeddings), results, face crops and the report contain names, file names and faces. They are git-ignored; **never publish or share them**. Use this only on your own library and with the knowledge of the people in it (and, where required, their consent or their guardians'). Check the law that applies to you (for example GDPR in the EU, KVKK in Turkey).

## Model license (important)

The face models are InsightFace's `buffalo_l`, shipped by Immich. The InsightFace **code** is MIT, but its **pretrained models and training data are for non-commercial research purposes only** (InsightFace README, "License"; commercial use requires a license from InsightFace). Personal use on your own library is the intended case here; do not use this tool in a commercial product or service. This repository contains no model files and downloads none.

## Requirements

- Immich v3.2.0 in Docker (other versions: untested), with its ML container having run face detection at least once (so the model cache exists).
- Docker with Compose, and Python 3.9+ on the host (standard library only for everything except tests).
- Access to the Immich Postgres container (default name `immich_postgres`) or any `psql` command (`PSQL_CMD`).
- An Immich API key (below).

## Setup

```bash
git clone https://github.com/ustacrak/immich-video-faces.git && cd immich-video-faces
cp .env.example .env        # edit it: LIBRARY_HOST_PATH, MODEL_CACHE_VOLUME, IMMICH_URL, key ...
mkdir -p data
docker volume ls | grep model-cache      # find the name of Immich's ML model cache volume
```

- `LIBRARY_HOST_PATH` must be the host folder Immich keeps originals in, and `LIBRARY_CONTAINER_PATH` the path Immich sees it at (the prefix of `originalPath` in its DB, usually `/data`). External libraries: see `docker-compose.external-library.example.yml`.
- **API key** (Immich > Account Settings > API Keys): grant **only** `face.create` (for `add`) and `face.delete` (for `undo`). Nothing else is needed. Put it in `.env` as `IMMICH_API_KEY`, or in a file (`chmod 600`) referenced by `IMMICH_API_KEY_FILE`. The key is never printed or logged.

## Usage

```bash
python3 -m immich_video_faces export          # read-only dump from the database
docker compose run --rm scan                  # slow on CPU: hours for a large library; resumable
python3 -m immich_video_faces add             # DRY RUN: shows how many faces would be added
python3 -m immich_video_faces add --apply --test-one   # add only the single strongest match, check it in Immich
python3 -m immich_video_faces add --apply     # add all
python3 -m immich_video_faces report          # open data/report/report.html
```

`scripts/update.sh` chains these (cron-friendly; `APPLY=1` to write). Settings (frame interval, thresholds, CPU/RAM limits, temperature pause) are in `.env.example`.

## Undo

```bash
python3 -m immich_video_faces undo            # dry run: counts what would be removed
python3 -m immich_video_faces undo --apply    # deletes via the API
```

Only faces with source `manual` whose (video, person) pair is in `data/added.tsv` are touched. If you drew a manual face for the same person on the same video yourself afterwards, it is removed too.

## Security notes

- Database access: every SQL statement is a fixed `SELECT` (no user input is interpolated; non-SELECT is refused in code), and the default command opens the session with `default_transaction_read_only=on`. With a custom `PSQL_CMD` the same setting is passed through the `PGOPTIONS` environment variable.
- Writes to Immich happen only through its public API, never by SQL.
- The report HTML-escapes all names and file names, and builds links only for UUID asset ids.
- Do not run the scan or `add` as a user that can read data you would not want processed; the scan container mounts your library read-only.

## Limits

- Matching depends on your naming: only people you have already named (and not hidden) are found. Wrong names in Immich produce wrong matches.
- One frame every `SCAN_INTERVAL` seconds (default 4): short appearances are missed; "time on screen" is approximate.
- One face per (person, video) is added, from the best frame, not one per appearance.
- CPU only; large libraries take hours or days. Automated tests cover the pure logic and the API flow against a stub server (see below), **not** the database queries or the scan itself (those were checked by hand once, see the status note at the top).
- Immich-internal schema (`personGroupId`, `face_search`, `asset_face.sourceType`) can change between releases.

## Tests

```bash
python3 -m unittest discover -s tests -v      # needs numpy; uses made-up vectors, a local stub server, no Immich
```

## License and credits

AGPL-3.0 (see `LICENSE`), the same license as [Immich](https://github.com/immich-app/immich): `scan.py` imports Immich's face helpers inside Immich's own image and closely follows the processing steps of its face detector/recognizer. Copyright (C) 2026 ustacrak. InsightFace models: see "Model license" above. Not affiliated with Immich or InsightFace.

Built with help from Claude Code.

---

## Kısaca (Türkçe)

**Ne yapar:** Immich, videolarda yüzü yalnız küçük resim karesinde aradığı için kişilerin videoları eksik kalır. Bu araç videoyu belirli aralıklarla kare kare tarar, Immich'te zaten adlandırdığınız kişilerle eşleştirir ve Immich'in resmî API'siyle (elle etiket olarak) ekler. Her şey kendi sunucunuzda kalır, internete bir şey gönderilmez.

**Kurulum ve kullanım:** `.env.example` dosyasını `.env` olarak kopyalayın; kitaplığın yolunu ve model önbelleği volume adını yazın. API anahtarına yalnız `face.create` ve `face.delete` izni verin. Sırayla: `export`, `docker compose run --rm scan`, `add` (varsayılan deneme modudur, hiçbir şey yazmaz), uygun görünce `add --apply`, sonra `report`. Geri almak için `undo --apply`.

**Uyarılar:** Yüz tanıma biyometrik veridir; yalnız kendi kitaplığınızda ve kişilerin bilgisiyle kullanın, dışa aktarılan dosyaları (`data/`) asla paylaşmayın. InsightFace `buffalo_l` modellerinin lisansı kodunkinden farklıdır ve ticari kullanıma izin vermez. Eklemeden önce veritabanınızı yedekleyin.

Bu proje Claude Code yardımıyla geliştirildi.
