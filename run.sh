#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gpu=${GPU_ID:-0}
cache=${SDTRY_CACHE:-"$PWD/.cache"}
mkdir -p "$cache" results
cache=$(cd "$cache" && pwd)
docker info >/dev/null
command -v git >/dev/null
node=$(hostname)
rev=fafd5cd362a49d58a40c5920495dfc898e5bd614
source_dir="$cache/input-$rev"
if [[ ! -f "$source_dir/ready" ]]; then
    tmp=$(mktemp -d "$cache/input.XXXXXXXX")
    git -C "$tmp" init -q
    git -C "$tmp" fetch --depth=1 https://github.com/WHYFeature/SD.git "$rev"
    for name in smoke.jsonl performance.jsonl; do
        git -C "$tmp" show "FETCH_HEAD:src/requests/$name" > "$tmp/$name"
    done
    mkdir -p "$source_dir"
    mv "$tmp/smoke.jsonl" "$tmp/performance.jsonl" "$source_dir/"
    touch "$source_dir/ready"
fi
image="sdtry:$(git rev-parse --short=12 HEAD)"
docker build --platform linux/amd64 -t "$image" .
docker run --rm --init --platform linux/amd64 --gpus "device=$gpu" --shm-size=2g \
    -v "$cache:/cache" -v "$source_dir:/source:ro" -v "$PWD/results:/results" \
    -e SDTRY_HOST="$node" -e SDTRY_GIT="$(git rev-parse HEAD)" \
    -e SDTRY_IMAGE="$(docker image inspect --format '{{.Id}}' "$image")" "$image"
