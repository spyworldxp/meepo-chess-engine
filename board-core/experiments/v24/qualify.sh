#!/usr/bin/env bash
# Usage: qualify.sh DATA_DIR PYTHON FASTCHESS SF19. Launch only after all teachers closed.
set -euo pipefail
DATA=$(realpath "$1"); PY=$(realpath "$2"); FC=$(realpath "$3"); SF=$(realpath "$4")
# Avoid resolving a venv's Python symlink: preserve its package search environment.
PY="$2"
HERE=$(cd "$(dirname "$0")" && pwd); CORE=$(cd "$HERE/../.." && pwd)
mkdir -p "$HERE/artifacts"
for tag in sf-only ensemble; do
    feature=v24-ensemble
    if [[ "$tag" == sf-only ]]; then feature=v24-stockfish-only; fi
    cp "$DATA/$tag.nnue" "$CORE/networks/meepo-$feature.nnue"
    "$PY" -B "$CORE/training/reference.py" "$DATA/$tag.nnue" --parity "$HERE/artifacts/$tag-parity.tsv"
done
cd "$CORE"; export CARGO_BUILD_JOBS=2 CARGO_TARGET_DIR="$DATA/test-target"
for tag in sf-only ensemble; do
    feature=v24-ensemble
    if [[ "$tag" == sf-only ]]; then feature=v24-stockfish-only; fi
    nice -n 12 cargo build --release --locked --offline --features "$feature" --bin meepo-stage6
    cp "$CARGO_TARGET_DIR/release/meepo-stage6" "$DATA/$tag-meepo"
    "$PY" -B validation/stage5/parity.py "$DATA/$tag-meepo" "$DATA/$tag.nnue" --mode nnue > "$DATA/$tag-parity.txt"
    "$FC" --compliance "$DATA/$tag-meepo" > "$DATA/$tag-compliance.log" 2>&1
done
# Separate immutable executable copies. One 200-game run at a time, restricted CPU affinity outside.
for tag in sf-only ensemble; do
    "$PY" -B "$HERE/arena.py" "$tag" "$DATA" "$FC" "$SF" "$DATA/$tag-meepo"
done
