#!/usr/bin/env bash
# One full pass: export -> scan new videos -> add (dry run unless APPLY=1) -> report. Safe to run from cron.
#   ./scripts/update.sh            # dry run: nothing is written to Immich
#   APPLY=1 ./scripts/update.sh    # also add faces
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
exec 9>data/.lock
flock -n 9 || { echo "another run is in progress"; exit 0; }

python3 -m immich_video_faces export
docker compose run --rm scan
if [ "${APPLY:-0}" = 1 ]; then
  python3 -m immich_video_faces add --apply
else
  python3 -m immich_video_faces add
fi
python3 -m immich_video_faces report
