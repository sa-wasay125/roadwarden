#!/usr/bin/env bash
# Checks a built image end to end: starts it locked down, sends a generated video, waits for the result.
#   bash scripts/docker_smoke.sh [1 if built with OCR=1]
set -euo pipefail
ocr=${1:-0}; img=${IMAGE:-roadwarden}; key=smoke-test-key-0123456789; port=${PORT:-8123}; url=http://127.0.0.1:$port
tmp=$(mktemp -d); name=rw-smoke-$$
trap 'docker logs $name 2>&1 | tail -30; docker rm -f $name >/dev/null; rm -rf "$tmp"' EXIT

docker run --rm "$img" sh -c 'ffmpeg -loglevel error -f lavfi -i testsrc=size=640x360:rate=25:duration=2 -c:v libx264 -pix_fmt yuv420p /tmp/v.mp4 && cat /tmp/v.mp4' > "$tmp/v.mp4"
docker run -d --name $name --read-only --tmpfs /tmp:size=2g --cap-drop ALL --security-opt no-new-privileges:true \
  -e ROADWARDEN_API_KEY=$key -v /data/runs -p 127.0.0.1:$port:8000 "$img" >/dev/null
c() { curl -s --noproxy '*' -H "Authorization: Bearer $key" "$@"; }
for _ in $(seq 60); do c "$url/health" | grep -q true && break; sleep 1; done

[ "$(curl -s --noproxy '*' -o /dev/null -w '%{http_code}' "$url/v1/jobs")" = 401 ] || { echo "FAIL: open without a key"; exit 1; }
id=$(c -F "video=@$tmp/v.mp4" -F scene=@configs/scene_sample.yaml "$url/v1/jobs" | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
for _ in $(seq 120); do r=$(c "$url/v1/jobs/$id"); echo "$r" | grep -qE '"status":"(done|failed)"' && break; sleep 1; done
echo "$r"
echo "$r" | grep -q '"status":"done"' && echo "$r" | grep -q '"frames":50' || { echo "FAIL: job"; exit 1; }
c "$url/v1/jobs/$id/verify" | grep -q '"ok":true' || { echo "FAIL: verify"; exit 1; }
[ "$(docker exec $name id -u)" != 0 ] || { echo "FAIL: runs as root"; exit 1; }
docker exec $name pip list 2>/dev/null | grep -i ultralytics && { echo "FAIL: AGPL package inside"; exit 1; }
if [ "$ocr" = 1 ]; then
  ! docker logs $name 2>&1 | grep -q "plate reading off" || { echo "FAIL: plate reading is off"; exit 1; }
fi
echo "OK: image works"
