# Stage 5: original NNUE, incremental Rust inference, matched opponent qualification

2026-12-28 MYT. Research only, directly from Stage 4 `b72538a50ad01db8fcf6ff9da797bce9dc2fce55`. No stable promotion, post-search mate verifier, external weights, paid GPU, or Lazy SMP. Stage 6 requires fresh approval.

**Verdict:** the trained network runs correctly. It did not demonstrate improved chess strength: Stage 5 and the pinned Stage 4 baseline both lost **200/200** against the same full Stockfish 19 under the protocol below.

## What changed

- One `evaluate(&Position)` interface returns centipawns for the side to move. A position selected for NNUE carries two fixed [i32;32] accumulators. All six piece types for both sides are active features. Each view orients its own side to White, uses four relative king quadrants and shares the same embedding. The signed quantized output head consumes the side-to-move lane first and the opponent lane second. Clamp/scale and file layout are documented in [the model card](training/README.md). Static centipawns are fenced from the search's mate band.
- Move application/subtraction handles promotions, en passant, captures and the rook's move during castling. A king crossing its own quadrant rebuilds **only its own** perspective; the other lane receives normal deltas. Undo applies the inverse. A synthetic null preserves both lanes and changes which lane the output head reads first. Private pseudo-legality probes never evaluate or return a temporary child; they leave both accumulators untouched. No evaluator globals that change per game, heap allocation at search time, or runtime model parsing.
- Old binaries stay classical; the new Stage 5 UCI advertises `UseNNUE` (default true). Changing evaluator invalidates the search memory/TT, including when the library is used directly. Portable, safe Rust; fixed-width loops permit LLVM vectorization. No new unsafe intrinsics or separate architecture-specific SIMD speed claim.

## Network and validation

[Provenance and exact reproduction](training/README.md) · [data fingerprints](training/dataset.json) · [training history](training/metrics.json) · [fresh opening scores](training/opening-holdout.json). This is an original initialization, architecture/parameter fit and quantized artifact; the Stockfish program supplied **labels only**, not weights or source in this runtime.

- Model 196,812 bytes, SHA-256 `9087f0b30a86303e71488117f5a4948a30fcae19fa0a2e5138fa559aa407b8fd`. Two independent RTX 5080 runs of 16 epochs and 4,032 optimizer steps produced byte-identical final weights and matching epoch metrics. 251,798 unique training positions (249,789 from cached Lichess CC0, 2,009 locally labeled by SF19), 259 validation and 256 held-out local test positions. V20's 200 games contribute 160/20/20 by complete opening pairs. Public Lichess rows lack game IDs, so **no game-group independence claim for public rows**; they're train-only. File reflection, side normalization and key overlap checks exclude test/validation trajectories and evaluation opening roots/prefixes from training. See limitations on transpositions and selection bias in the model card.
- Held-out V20 test MAE: **306.80 cp** vs **275.40** for [the exact pinned Stage 4 material+PST evaluator](training/stage4-classical.json), **286.21** for simple material and **411.23** for a constant zero. On 100 separately generated, balanced SF19-screened opening positions, MAE **42.66** vs **44.96** for constant zero; RMSE **56.60** vs **51.79**. Neither static comparison establishes a playing-strength gain. The opening screen was not a benchmark of tactical/endgame positions.
- 91 Rust tests pass in debug and release; format, Clippy `-D warnings`, and the 5 pre-existing SPRT harness tests pass. All 14 original exact perft numbers remain unchanged, including start d5 **4,865,609**, Kiwipete d4 **4,085,603**, rook endgame d5 **674,624**.
- **858/858** independent Python file-decoder results match release Rust scores exactly, in addition to 16 pinned cross-language fixtures. **3,840** random legal moves, inverses, and **3,707** nulls matched full refresh. Named cases cover both castling flanks/colors, en passant from both sides, quiet/capture underpromotions, and one-/two-axis king quadrant crossings. Tests check full board restore and independent Zobrist recomputation.
- Minimax equivalence with classical and neural leaf scores under nonselective search, exact mate-in-1/2/3 with selective toggles on and off where tested, TT mate-ply conversion, material/stalemate/repetition/rule-50, asynchronous stop, timing and node limits verified. Real NNUE search allocation counter: **0** at completed depth 5 / 11,556 nodes and at a 257-node interrupt. Independent python-chess client: **128/128** legal search replies and **2/2** correct terminal replies. Fastchess UCI compliance: **40/40**.

## Performance and playing strength

A single pinned logical CPU (17), 10 alternating trials per mode after two warmups, same three FENs. Hot inference measures a prepared accumulator, **not** refresh or update cost. During a full search the cost of move updates and recalculation is included. Data: [all timings](validation/stage5/bench.tsv).

|Mode|Warm static call (ns)|Depth 5: nodes / time / NPS|Depth 6: nodes / time / NPS|
|---|---:|---:|---:|
|Classical|54.9|25,352 / 20 ms / 1,241,312|157,218 / 144.5 ms / 1,087,280|
|Original NNUE|42.1|40,060 / 34 ms / 1,160,470|114,186 / 92.5 ms / 1,224,016|

Cold CLI fallback `UseNNUE=false` and the separate original Stage 4 release searched exactly 8,921 / 25,352 / 157,218 nodes on the fixed suite at depth 4/5/6. Timing is machine-dependent; a different evaluation changes cutoffs and thus the tree and node count.

100 independent opening roots (nine to twelve random legal plies, retained only if the full teacher's 8,192-node white score was within ±90 cp). Same roots twice per build with colors reversed, sequential order, 4,096 nodes per move **for both sides**, 1 thread/16 MiB Hash each, full SF19 (Skill 20, limit strength false), fresh engine process per game, generous backup clock 300s + 5s, no resignation/score adjudication. A common 200-move cap was never reached. This is node-limited competition, **not** tournament time or an unrestricted-strength Elo comparison. Screening deliberately biases toward near-equal positions according to Stockfish.

|Opponent: full SF19|Games|W|D|L|Termination|
|---|---:|---:|---:|---:|---|
|Pinned Stage 4 classical|200|0|0|200|200 checkmates|
|Stage 5 original NNUE|200|0|0|200|200 checkmates|

Independent python-chess replay verified every ply, unique opening pair and terminal result in both sets. [Baseline PGN](validation/stage5/arena/baseline/games.pgn), [Stage 5 PGN](validation/stage5/arena/candidate/games.pgn), [opening trajectories](validation/stage5/arena/panel.json), [runner and exact settings](validation/stage5/arena/run.sh). No time/illegal forfeits, draws, or Meepo-vs-Meepo games. **Zero outright wins of 200, not the requested 90%. No SPRT/Elo gain claimed.** Future work should first diagnose eval/search disagreement, rather than infer that adding threads can close this gap.

## Reproduce from board-core

```sh
cargo fmt --all --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline -- --nocapture --test-threads=2
cargo test --locked --offline --release -- --nocapture --test-threads=2
cargo build --locked --offline --release --bins
sha256sum networks/meepo-s5.nnue
python3 tests/test_compare_sprt.py
fastchess --compliance ./target/release/meepo-stage5
python tools/stage2_uci_oracle.py target/release/meepo-stage5 --seed 0x5355 --positions 128
python validation/stage5/parity.py target/release/meepo-stage5 networks/meepo-s5.nnue
python validation/stage5/bench.py target/release/meepo-stage5 17 /tmp/new-stage5-bench.tsv
# Use a new output dir for each run, with independently pinned executable paths:
bash validation/stage5/arena/run.sh "$FASTCHESS" "$SF19" "$STAGE4" 4 /tmp/new-stage5/baseline
bash validation/stage5/arena/run.sh "$FASTCHESS" "$SF19" ./target/release/meepo-stage5 5 /tmp/new-stage5/candidate
python validation/stage5/arena/audit.py /tmp/new-stage5/baseline
python validation/stage5/arena/audit.py /tmp/new-stage5/candidate
```

For the last two matches create the new parent directory first. Substitute an available logical CPU for CPU 17. python-chess core 1.11.2 is needed by the opening/match/independent parity tooling, not by the Rust engine. See [earlier stage validation](STAGE4-VALIDATION.md) and the training card for exact dataset requirements.
