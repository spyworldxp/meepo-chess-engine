#!/usr/bin/env bash
# Run only after the chosen complete corpus is audited. Leave trained binaries
# and raw evidence separate until the branch's decision is recorded.
set -euo pipefail
if [ "$#" -ne 7 ]; then
  echo "usage: run_scale_research.sh PYTHON FROZEN_HEAD_EXPORT V5_BIN SF19_BIN CORPUS_JSONL RUN_DIR CPUS" >&2; exit 2
fi
py="$1"; export_engine="$2"; v5="$3"; sf="$4"; corpus="$5"; out="$6"; cpus="$7"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$out"
stage="${SCALE_STAGE:-all}"
case "$stage" in all|fit|matches|nodes|time) ;; *) echo "Unknown SCALE_STAGE" >&2; exit 2;; esac
if [ "$stage" = all ] || [ "$stage" = fit ]; then
for m in global phase; do
  f=(); if [ "$m" = phase ]; then f+=(--phase); fi
  "$py" tools/train_scale_ranking.py "$export_engine" "$corpus" "src/scale-ranking-$m.bin" "$out/$m-report.json" "${f[@]}"
  cargo test --offline --features "scale-ranking-$m"
  cargo clippy --offline --features "scale-ranking-$m" --all-targets -- -D warnings
  cargo build --release --offline --features "scale-ranking-$m"
  cp target/release/meepo "$out/meepo-$m"
  "$py" - "$out" "$m" <<'PY'
import sys,subprocess
from pathlib import Path
p,m=sys.argv[1:];v=[r.split('\t')for r in Path(f'{p}/{m}-report.parity.tsv').read_text().splitlines()]
out=subprocess.check_output([f'{p}/meepo-{m}','pretrained-score'],input='\n'.join(a for a,b in v)+'\n',text=True)
assert list(map(int,out.split()))==[int(b)for a,b in v]
print(m,len(v),'exact native integer parity cases')
PY
  sha256sum "$out/meepo-$m" "src/scale-ranking-$m.bin"
done
sha256sum "$out/meepo-global" "$out/meepo-phase" src/scale-ranking-global.bin src/scale-ranking-phase.bin > "$out/frozen.sha256"
fi
if [ "$stage" = fit ]; then exit 0; fi
# Both candidates and binary hashes are frozen before any game outcome.
sha256sum -c "$out/frozen.sha256"
for m in global phase; do
  if [ "$stage" != nodes ]; then
  for pair in v5 sf19; do
    if [ "$pair" = v5 ]; then opp="$v5"; title="Meepo v0.2.0"; else opp="$sf"; title="Stockfish 19"; fi
    for ms in 50 100; do
      if [ "$ms" = 50 ]; then book=tools/openings-scale-screen.txt; else book=tools/openings-scale-confirmation.txt; fi
      if [ -r /proc/stat ]; then grep -E '^cpu[0-9]* ' /proc/stat > "$out/$m-$pair-$ms.cpu-before.txt"; fi
      "$py" tools/benchmark_pairs.py "$out/meepo-$m" "$opp" "$book" "$out/$m-$pair-$ms.json" --ms "$ms" --cpus "$cpus"
      if [ -r /proc/stat ]; then grep -E '^cpu[0-9]* ' /proc/stat > "$out/$m-$pair-$ms.cpu-after.txt"; fi
      "$py" tools/export_matches.py "$out/$m-$pair-$ms.json" "$out/$m-$pair-$ms.pgn" "Meepo scale $m" "$title"
    done
  done
  fi
  if [ "$stage" != time ]; then
  "$py" tools/benchmark_equal_nodes.py "$out/meepo-$m" "$v5" tools/openings-scale-screen.txt "$out/$m-v5-8000.json" --nodes 8000 --cpus "$cpus"
  "$py" tools/export_matches.py "$out/$m-v5-8000.json" "$out/$m-v5-8000.pgn" "Meepo scale $m" "Meepo v0.2.0"
  fi
done
