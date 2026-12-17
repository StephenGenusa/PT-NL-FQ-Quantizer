#!/usr/bin/env bash
# Local side: pack what a fresh VM needs that is not public, into one tar to copy over (scp/rsync).
#   the committed branch as a git bundle, the release GGUF headers (test_bands / test_budget), and the calibration
#   input lists (task definitions and general prompts; inputs only, no generated sessions).
# Usage: pack.sh OUT.tar [INPUTS_DIR]   (INPUTS_DIR: dir holding scale800-tasks.jsonl and general-prompts.jsonl; default: nariq/encode/calibgen)
set -euo pipefail
OUT=$(realpath -m "$1")
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
INPUTS=${2:-$REPO/nariq/encode/calibgen}
[ -f "$INPUTS/scale800-tasks.jsonl" ] || INPUTS="$INPUTS/calibgen"
BRANCH=$(git -C "$REPO" rev-parse --abbrev-ref HEAD)
[ -z "$(git -C "$REPO" status --porcelain)" ] || { echo "pack.sh: commit first (the bundle holds commits only)"; exit 1; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
git -C "$REPO" bundle create "$T/nariq.bundle" "$BRANCH"
echo "$BRANCH $(git -C "$REPO" rev-parse HEAD)" > "$T/REVISION"
tar -C "$REPO/research/downloads" -cf "$T/gguf_headers.tar" gguf_headers
cp "$INPUTS/scale800-tasks.jsonl" "$INPUTS/general-prompts.jsonl" "$T/"
tar -C "$T" -cf "$OUT" .
sha256sum "$OUT"
