# v10 large-corpus preference research (in progress)

This branch is opt-in research, not a strength release. The completed corpus
and frozen [fit decision](fit/README.md) are verified; the global output head
has small nonzero deltas, while the phase candidate is the zero-delta control.
Nothing changes Meepo's default model or search. Playing-strength games, not
these positional diagnostics, determine the result.

## Data generation

Generate original mixed teacher/Meepo self-play, with opening randomization only
among plausible teacher moves. Nominate top three teacher moves and frozen
Meepo's own move. Label each candidate independently with a cold hash and equal
fixed-node budget (24,000 minimum). Give the **whole root** a second 48,000-node
label when the top two are very close, Meepo disagrees on a close/tactical
position, or the game is reserved for validation/test. Preserve both initial
and deep labels. The Meepo PV endpoint is searched independently at 3,500 nodes.
Mate positions and lopsided roots are deliberately not the focus of this
evaluation adapter; search still retains normal mate handling.

The shard generator restarts from completed atomic files only; the metadata
fingerprint binds all binary, opening, exclusion, seed and budget inputs.
Run disjoint chunk ranges pinned to non-overlapping cores. In this experiment
we use two games per chunk following an interrupted first run with 12-game
shards. Parent benchmark runs have independent core reservations.

Example (paths are placeholders for verified engine executables and original
synthetic chess JSONL data; no network is fetched by the generator):

```sh
python tools/generate_ranking_shards.py SF19 ME_EVAL tools/openings-smoke.txt shards \
  --exclude prior-static.jsonl prior-ranking.jsonl \
  --chunks 0:4 --cpus 0,1 --shard-games 2
python tools/merge_ranking_shards.py shards ranking.jsonl --expected-chunks 4 \
  --holdout-openings tools/openings-scale-screen.txt tools/openings-scale-confirmation.txt
```

Use the same configuration and additional disjoint chunk ranges to resume or
scale. Never reuse a chunk for another game group. The merger independently
replays every legal move and checks its leaf, node budget, sign and game split.
It removes cross-split overlap at the root **and** Meepo PV-leaf level, giving
untouched test games priority. Exact position keys omit clock counters and
normalize unavailable en-passant rights.

## Two predeclared architectures

Single global output delta (2,048 parameters), and material-phase experts
(three fused output heads, with shared-shrunk weights in training). The expert
uses the existing material-scale value to choose one output vector pair
without computing additional dot products. Inputs and old embedding weights
stay fixed, with the existing MIT license and attribution. A quarter unit
adapter shares the previously verified wide integer SIMD/scalar kernel.

The loss prefers candidate moves in the same root, downweights initially
unstable teacher rankings, balances root contributions, and includes
regularization in original weight units. Fix the regularization/gain grid
in code. Choose quantized candidate or zero delta using validation only.
Do not promote based on held-out positional diagnostic alone; verify Rust
integer parity, throughput, same-opening equal-node and equal-clock W/D/L.

```sh
cargo build --release --features head-export
cp target/release/meepo frozen-head-export
python tools/train_scale_ranking.py ./frozen-head-export ranking.jsonl \
  src/scale-ranking-global.bin global-report.json
python tools/train_scale_ranking.py ./frozen-head-export ranking.jsonl \
  src/scale-ranking-phase.bin phase-report.json --phase
cargo test --all-features
cargo build --release --features scale-ranking-global
cargo build --release --features scale-ranking-phase
```

Freeze and measure each binary independently before an integration with any
search speed optimizations. Predeclare two time budgets and separate opening
sets. Do not mistake deeper teacher labels, match draws, or faster evaluation
for a confirmed outright-win rate against unrestricted Stockfish 19.
