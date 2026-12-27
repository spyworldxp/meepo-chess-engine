# Reproduce the V22 decision tests and games

Use two separate release binaries, built with the same Rust toolchain and the default bundled evaluation weights: stable from the pinned `1113e0d` checkout, candidate from the V22 source freeze listed in README. No network or GPU is needed to play. The opponent was the official Stockfish 19 Linux x86-64 universal release, binary SHA-256 `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`. Check the installed binaries before running. Require Python + python-chess (chess 1.11.2). Prefer a private scratch directory and uncontended physical cores. The files published here are immutable samples; clone/work in scratch instead of overwriting them.

```bash
# From each revision in distinct build directories:
cargo build --release --locked
cargo test --locked
# In the candidate checkout:
cargo test --locked --all-features
cargo test --locked --no-default-features
cargo clippy --locked --all-features --all-targets -- -D warnings
cargo fmt -- --check
# Set BASE, CAND, SF, FREEZE, and OUT to your two builds, official SF, candidate SHA, and output folder.
python -B tools/verify_reference.py "$CAND" --positions 64
python -B tools/verify_tactics.py "$CAND" --count 12 --nodes 16000
"$CAND" perft 5
"$CAND" perft 4 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1'
python -B tools/v22/regression.py --stable "$BASE" --v22 "$CAND" --sf "$SF" --out "$OUT/known-root.json"
python -B tools/v22/diagnostics_score.py --roots docs/v22/diagnostics-roots.json --cpu 1 --stable "$BASE" --candidate "$CAND" --sf "$SF" --candidate-commit "$FREEZE" --out "$OUT/diagnostics.json"
```

The fixed opening book is [openings.json](openings.json). It was created before the candidate games. For legal replay of archived PGNs, telemetry checksums, opening/color verification and paired intervals, copy the evidence directory to scratch and run `python -B tools/v22/panel_compare.py "$OUT/report"`. To play fresh games use:

```bash
mkdir -p "$OUT/report" "$OUT/raw"
cp docs/v22/openings.json "$OUT/report/openings.json"
# N=6 for the predeclared descriptive pilot, N=25 only if every diagnostic gate passed.
COMMON=(--sf "$SF" --stable "$BASE" --candidate "$CAND" --commit "$FREEZE" --pairs "$N" --cores 0,2,4,6 --book "$OUT/report/openings.json" --raw "$OUT/raw" --publish "$OUT/report")
python -B tools/v22/panel_run.py "${COMMON[@]}" --stage nodes-stable
python -B tools/v22/panel_run.py "${COMMON[@]}" --stage nodes-candidate
python -B tools/v22/panel_run.py "${COMMON[@]}" --stage time-both
python -B tools/v22/panel_compare.py "$OUT/report"
```

Hashes pin the original builds. A deliberate fresh stable rebuild can be accepted with `--allow-rebuild` (match runner) or `--allow-stable-rebuild` (diagnostic scorer); always verify the source first. Same-time trials are hardware-, OS- and load-dependent. Results in each PGN come from chess terminal positions, including claimable draws, not score adjudication. Scorer uses actual UCI bestmove; last completed UCI principal variation or depth is separate metadata.
