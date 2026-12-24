#!/usr/bin/env bash
# Supplementary deterministic target reference; predeclared before any SF19
# clock results because VM steal exceeded 65% on the first baseline screen.
set -euo pipefail
if [ "$#" -ne 5 ]; then echo "usage: run_body_sf_nodes.sh PYTHON CANDIDATE SF19 RUN_DIR CPUS" >&2; exit 2; fi
py="$1";candidate="$2";opp="$3";out="$4";cpus="$5"
sha256sum -c "$out/frozen.sha256"
"$py" tools/benchmark_equal_nodes.py "$candidate" "$opp" tools/openings-scale-screen.txt "$out/body-sf19-8000.json" --nodes 8000 --cpus "$cpus"
"$py" tools/export_matches.py "$out/body-sf19-8000.json" "$out/body-sf19-8000.pgn" "Meepo v11 neural body" "Stockfish 19"
