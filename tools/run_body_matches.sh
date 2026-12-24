#!/usr/bin/env bash
# Freeze binary and model first. Same paired opening sets as v10, fixed
# stages independent of outcomes. Both engines share a pinned CPU per pair.
set -euo pipefail
if [ "$#" -ne 6 ]; then
  echo "usage: run_body_matches.sh PYTHON CANDIDATE V5 SF19 RUN_DIR CPUS" >&2; exit 2
fi
py="$1";candidate="$2";v5="$3";sf="$4";out="$5";cpus="$6"
stage="${BODY_STAGE:-all}"; case "$stage" in all|nodes|time) ;; *) exit 2;; esac
sha256sum -c "$out/frozen.sha256"
if [ "$stage" != time ]; then
  "$py" tools/benchmark_equal_nodes.py "$candidate" "$v5" tools/openings-scale-screen.txt "$out/body-v5-8000.json" --nodes 8000 --cpus "$cpus"
  "$py" tools/export_matches.py "$out/body-v5-8000.json" "$out/body-v5-8000.pgn" "Meepo v11 neural body" "Meepo v0.2.0"
fi
if [ "$stage" != nodes ]; then
 for pair in v5 sf19; do
  if [ "$pair" = v5 ]; then opp="$v5";title="Meepo v0.2.0"; else opp="$sf";title="Stockfish 19"; fi
  for ms in 50 100; do
   if [ "$ms" = 50 ]; then book=tools/openings-scale-screen.txt; else book=tools/openings-scale-confirmation.txt; fi
   if [ -r /proc/stat ]; then grep -E '^cpu[0-9]* ' /proc/stat > "$out/body-$pair-$ms.cpu-before.txt"; fi
   "$py" tools/benchmark_pairs.py "$candidate" "$opp" "$book" "$out/body-$pair-$ms.json" --ms "$ms" --cpus "$cpus"
   if [ -r /proc/stat ]; then grep -E '^cpu[0-9]* ' /proc/stat > "$out/body-$pair-$ms.cpu-after.txt"; fi
   "$py" tools/export_matches.py "$out/body-$pair-$ms.json" "$out/body-$pair-$ms.pgn" "Meepo v11 neural body" "$title"
  done
 done
fi
