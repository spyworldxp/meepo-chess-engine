# Reproduce locally

Requirements: Git, Linux, Rust (`Cargo.lock`), python-chess 1.999 / chess 1.11.2, PyTorch 2.12.0 + CUDA 13.0 for the original fit, and a separate unmodified [official Stockfish 19 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19). Use a fresh checkout of this branch and scratch directory; change CPU IDs to ones available on your machine. The archived opening book, legal games and non-secret labels are supplied; reproducibility does not depend on retaining a local copy of the original scratch work. The default Rust build does not enable the experimental feature. Timings, binary digests and fixed-node PVs can vary with architecture, compilers, libraries, and SF's runtime CPU dispatch.

```bash
# Run from the root of the isolated V20 research checkout.
set -eu
OUT=$(mktemp -d)
SF=/path/to/stockfish-linux-x86-64-universal
PY=/path/to/python-with-python-chess-and-pytorch
D=docs/v20-training
B=$D/openings.json
export CARGO_BUILD_JOBS=2
git worktree add --detach "$OUT/stable-src" 1113e0da0fbafdc4d8f8b32caa4376baccf7aa81
git worktree add --detach "$OUT/zero-src" bbd7a3165fd63595f18b1a66c6c08b0c2e683364
CARGO_TARGET_DIR="$OUT/stable-build" cargo build --release --locked --manifest-path "$OUT/stable-src/Cargo.toml"
CARGO_TARGET_DIR="$OUT/zero-build" cargo build --release --locked --features v20-residual --manifest-path "$OUT/zero-src/Cargo.toml"
STABLE=$OUT/stable-build/release/meepo
ZERO=$OUT/zero-build/release/meepo
mkdir -p "$OUT/reports"
# Regenerate (or inspect/use B directly). Generated final roots were screened at 12k nodes.
nice -n 12 "$PY" tools/v20/panel.py book --sf "$SF" --book "$OUT/book.json"
# The original book is the controlling input even if a different architecture generates other roots.
nice -n 12 "$PY" tools/v20/panel.py panel --sf "$SF" --meepo "$STABLE" --book "$B" --panel train --raw "$OUT/train" --publish "$OUT/reports"
# Or expand the supplied exact original PGNs into $OUT/train-original/G000.pgn ... G199.pgn.
mkdir "$OUT/train-original"
"$PY" - "$D/training-games.pgn" "$OUT/train-original" <<'PY'
import chess.pgn, pathlib,sys
out=pathlib.Path(sys.argv[2]);i=0
with open(sys.argv[1]) as f:
    while (game:=chess.pgn.read_game(f)):
        (out/f'G{i:03}.pgn').write_text(str(game)+'\n\n');i+=1
assert i==200
PY
nice -n 12 "$PY" tools/v20/label.py "$OUT/train-original" "$SF" "$OUT/labels.jsonl.gz" "$OUT/labels-summary.json" --scratch "$OUT/shards" --workers 2 --nodes 32000
# Frozen labels, not game outcomes, supply training and holdout static metrics.
nice -n 12 "$PY" tools/v20/fit.py "$D/labels.jsonl.gz" "$ZERO" "$OUT/residual_model.rs" "$OUT/fit-metrics.json" --device cuda
diff -u src/residual_model.rs "$OUT/residual_model.rs"
CARGO_TARGET_DIR="$OUT/new-build" cargo test --locked --features v20-residual
CARGO_TARGET_DIR="$OUT/new-build" cargo build --release --locked --features v20-residual
CAND=$OUT/new-build/release/meepo
nice -n 12 "$PY" tools/v20/panel.py panel --sf "$SF" --meepo "$STABLE" --book "$B" --panel stable --raw "$OUT/stable-panel" --publish "$OUT/reports"
nice -n 12 "$PY" tools/v20/panel.py panel --sf "$SF" --meepo "$CAND" --name 'Meepo V20 bounded residual' --book "$B" --panel candidate --raw "$OUT/candidate-panel" --publish "$OUT/reports"
# Cross-check the published immutable evidence; use your own reports folder with opening book/labels copied to audit a replay.
"$PY" tools/v20/audit.py "$D" train stable candidate --out "$OUT/pgn-audit.json"
"$PY" tools/v20/compare.py "$D" "$OUT/paired-comparison.json"
```

The training PGN set always has exactly 200 full games (100 book positions × white and black). Stable and V20 external evaluations are two further separate 32-game panels, never added to the count for training or used to select the model. All games are against Stockfish, not against another Meepo build.

Additional independent check of the included teacher FENs, legal PVs, actual moves and counterfactual children: `"$PY" tools/v20/audit_labels.py "$D" --out "$OUT/label-audit.json"`. Check trained Rust/Python bit-exact fixed-point predictions after your own rebuild: `"$PY" tools/v20/verify_fit.py "$D/labels.jsonl.gz" "$OUT/fit-metrics.json" "$OUT/residual_model.rs" "$ZERO" "$CAND" "$OUT/deployment-verify.json"`. Use your reproduced fit metrics for the latter command: they record the digest of your own compiler's extractor and the actual quantized model source.
