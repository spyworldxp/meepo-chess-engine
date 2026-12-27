# Stage 3: verified transposition table and move ordering

2026-12-28 MYT. Isolated research branch `research/v23-stage3-tt-ordering`, built from Stage 2 `55544a224806a355e659debff042d4d171a4d72e`. Work here is in the independent `board-core` Rust crate; the top-level stable engine was not changed.

## What changed

- Four slots per hash bucket, full 64-bit Zobrist key check, depth, lower/upper/exact bound, best move and node-relative score. Convert mate scores of either sign on write and on read, before testing the caller's window. Prefer proved, deeper entries and allow a replacement slot. Validate the cached move against the complete legal move list before using it.
- Conservative bound reuse: both positions must have a zero halfmove clock, identical main-search depth, and the same quiescence setting. A zero clock resets both 50-move and repetition history. Other positions may reuse a legal ordering hint, **not the score**, even when the clocks are equal. Check terminals and draw rules before TT use. Qsearch does not write or probe TT scores. This sacrifices hits but preserves the meaning of an exact fixed-depth result.
- Search all legal moves as before, ordered by validated TT move, non-losing captures/promotions (SEE then MVV-LVA), two killers, side-specific quiet history, then losing captures/promotions. Stable generation-order tiebreak; no SEE pruning. SEE uses king-safe recaptures on the destination, recomputes x-rays, and accounts for en passant and promotion. It can decline further local exchange, so it is not a substitute for search or checkmate detection.
- Fixed-capacity buffers and preallocated hash storage. Cooperative stop/deadline checks inside costly SEE and while building order lists. Abort without a partial score; publish only the last completed iteration (or an unscored legal fallback). A single search thread, as in Stage 2. No PVS, check extension, null move, LMR, separate mate verifier, SMP or NNUE.

## Reproduce

From `board-core/` on Linux x86-64 (verified rustc 1.100.1), run:

```sh
cargo fmt --all --check
cargo clippy --offline --locked --all-targets -- -D warnings
cargo test --offline --locked -- --nocapture --test-threads=2
cargo test --offline --locked --release -- --nocapture --test-threads=2
cargo build --offline --locked --release --bins
# Optional independent client: python-chess 1.999 (chess module 1.11.2).
python tools/stage2_uci_oracle.py target/release/meepo-stage3
python tools/stage2_uci_oracle.py target/release/meepo-stage3 --seed 0x5333 --positions 128
# STAGE2 points to the release executable built from the pinned Stage 2 commit.
python tools/stage3_uci_parity.py "$STAGE2" target/release/meepo-stage3
fastchess --compliance ./target/release/meepo-stage3
python3 tests/test_compare_sprt.py
```

**59 passed, 0 failed** in each Rust profile: 39 library, 4 UCI binary unit, 3 allocation, 13 real-process protocol tests. Format and Clippy passed. The common protocol suite also runs against the original stage's plain mode. The unchanged perft/movegen/hash/hash-restoration suite ran with debug assertions. All 14 exact counts:

| Position | d1 | d2 | d3 | d4 | d5 |
|---|---:|---:|---:|---:|---:|
| Start | 20 | 400 | 8,902 | 197,281 | 4,865,609 |
| Supplied Kiwipete | 48 | 2,039 | 97,862 | 4,085,603 | not requested |
| Supplied rook ending | 14 | 191 | 2,812 | 43,238 | 674,624 |

- TT and ordering separately on/off: all four configurations agreed with exhaustive white-max/black-min on the score and an optimal root move at 5 positions × depths 1–3 (60 configuration cases). The oracle shares board legality/static eval, not search or cutoffs. Cached and cold mate-in-1/2/3 and losing-mate delay, quiescence, draw history and near-rule-50 tests passed. A repeated exact root at depth 1 finished in a single node; incompatible context did not take that cutoff.
- Legal SEE: 12 explicit pin/king/x-ray/EP/promotion fixtures and 618 seeded tactical moves agreed with a separate whole-board legal exchange tree. Tests check stage order, stale hints, no duplicate moves, history saturation, qsearch filtering, and cancellation during a list build and a recursive exchange.
- Allocator output: `Stage 3 cold TT + ordering: depth 4, 2106 nodes, 0 allocations`. This counts the calling thread's real search after table/board initialization, excluding process startup and UCI I/O.
- Real UCI protocol: handshake, independent toggles, hash resizing/clearing, depth/node/time controls, asynchronous stop and ready, draw/terminal handling and legal fallbacks passed. Independent python-chess smoke seeds: **64/64** and **128/128** legal responses under a 256-node budget, each with two correct terminal no-move responses. In a distinct fixed-depth release comparison, all **40/40** qsearch-off and **8/8** qsearch-on parity cases returned equal scores and legal moves vs the pinned Stage 2 binary. The 8 are a subset of the 40 positions.
- Actual official fastchess v1.8.3-alpha UCI compliance: **40/40** steps, `Engine passed all compliance checks.` Existing two-build SPRT harness contract: **5/5 tests**. These checks are **not engine matches**.

## Fixed-depth bench

Three unchanged Stage 2 benchmark FENs, normal quiescence, equal depths. Five alternating fresh-process runs per binary and depth, restricted to the same Linux CPU. Medians below; node counts identical across repeats. Times are rounded by the CLI. To reproduce, repeat these per-depth command pairs five times (`CPU` is one available CPU):

```sh
taskset -c "$CPU" "$STAGE2" bench 4
taskset -c "$CPU" target/release/meepo-stage3 bench 4
# Repeat with bench 5.
```

| Depth | Engine | Nodes | Median time | Median NPS |
|---:|---|---:|---:|---:|
| 4 | Stage 2 | 118,622 | 69 ms | 1,709,780 |
| 4 | Stage 3 | 5,404 | 5 ms | 1,039,189 |
| 5 | Stage 2 | 1,510,415 | 928 ms | 1,626,184 |
| 5 | Stage 3 | 36,908 | 24 ms | 1,485,518 |

Ordering adds work per visited node, so NPS alone went down here. The much smaller tree reduced overall search time on these three positions. This does not predict a time-controlled win rate. No match, SPRT verdict, or Elo gain is claimed. Unknown pre-FEN repetitions still require move history; timing is cooperative rather than hard real time. **Stage 3 stops here pending separate Stage 4 approval.**
