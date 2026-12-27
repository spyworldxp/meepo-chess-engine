# Stage 2 acceptance: a playable baseline, not a strength result

Built directly from Stage 1 commit `518acb47971a9487bfba4a7875db035200e4c071` in the isolated `research/v23-stage2-search` branch. The top-level stable engine is not used by these tests. Linux x86-64; rustc 1.100.1. Run the commands below **inside `board-core/`**.

## Final verification

```sh
cargo fmt --all --check
cargo clippy --offline --locked --all-targets -- -D warnings
cargo test --offline --locked -- --nocapture
cargo test --offline --locked --release -- --nocapture
cargo build --offline --locked --release
```

Both Rust test profiles: **36 passed, 0 failed** (26 library + 2 UCI unit + 1 board allocator + 1 search allocator + 6 UCI subprocess tests). Test profile uses optimization with debug assertions enabled. Warnings-as-errors and formatting both passed. The original board/movegen/attack routines and their published perft expectations were not modified.

| Perft position | d1 | d2 | d3 | d4 | d5 |
|---|---:|---:|---:|---:|---:|
| Start | 20 | 400 | 8,902 | 197,281 | 4,865,609 |
| Supplied Kiwipete | 48 | 2,039 | 97,862 | 4,085,603 | not requested |
| Supplied rook endgame | 14 | 191 | 2,812 | 43,238 | 674,624 |

- The Stage 1 seeded make/unmake test also made and restored 3,666 legal moves. Debug board/hash invariants stayed enabled under search.
- On 5 test positions × depths 1, 2, 3, with quiescence off, plain alpha-beta agreed with independent exhaustive white-max/black-min minimax on score and on membership of the selected move in the set of optimal moves. The reference shares only the board and static evaluator, not engine search, cutoffs, draw/material routines or move selection. A separate exhaustive quiescence comparison exercised quiet promotions, captures, en passant and quiet check evasions.
- Forced mates in 1, 2 and 3 moves matched exact root mate distances; a defender test selected a four-ply delay over a two-ply loss. Terminal mate/stalemate, rule-50 edge cases, real threefold histories, insufficient material and positions that merely cannot force mate were covered separately. No transposition score tests are claimed before Stage 3.
- Counting allocator, warmed production search function: `depth 3 / 8858 searched nodes / 0 heap allocations`. Positive control detected a known allocation. This measures search, not UCI I/O or process/thread startup.
- UCI integration exercised a real subprocess: handshakes, startpos/FEN/moves, rejected positions without partial state changes, clock/nodes/depth control, stop/ready interleaving, correct last completed iteration or legal emergency fallback, nonresponse before `stop` in infinite mode, and deterministic bench nodes.

### External client and benchmark

```sh
# Optional test environment: Python package python-chess 1.999 (chess module 1.11.2).
python tools/stage2_uci_oracle.py target/release/meepo-stage2
target/release/meepo-stage2 bench 4
target/release/meepo-stage2 bench 4
```

Observed:

```text
python-chess 1.11.2; seed=0x53544732; legal replies=64/64; terminal no-move replies=2/2; node budget=256
info string bench positions=3 depth=4 quiescence=true nodes=118622 time_ms=61 nps=1920213
info string bench positions=3 depth=4 quiescence=true nodes=118622 time_ms=60 nps=1945132
```

This fixed suite uses startpos, a castling-rooks middlegame and the supplied rook ending. A highly tactical Kiwipete fixture was removed **from the timing benchmark only**, as unpruned quiescence made the debug smoke impractically slow. Its original **perft acceptance test was retained unchanged**. NPS is search nodes/second on one host, not speedup vs another engine or a strength metric.

### Fastchess compatibility and SPRT apparatus

Used official [fastchess v1.8.3-alpha](https://github.com/Disservin/fastchess/tree/d7b47e8dec6b564aaf4cbb2922ab37e6c6761e75), freshly built from the pinned source, outside the repository. The native UCI compliance test passed all **40/40** steps:

```sh
fastchess --compliance ./target/release/meepo-stage2
bash -n tools/compare-sprt.sh
python3 tests/test_compare_sprt.py
tools/compare-sprt.sh --candidate target/release/meepo-stage2 --baseline target/debug/meepo-stage2 \
  --book tools/preflight-smoke.epd --pairs 4 --fastchess "$(command -v fastchess)" --dry-run
```

Output: `Engine passed all compliance checks.`; harness contract tests: `Ran 5 tests ... OK`; real runner/build/book preflight: `DRY RUN: no games started; no files written.` The four included openings are for preflight only, **not** an adequate strength-test book.

For a later *authorized* comparison, supply the actual candidate and reference standalone binaries, a sufficiently large independent EPD opening suite and a fresh output directory. Choose `--run --out NEW_DIR` instead of `--dry-run`. The script fixes equal clock controls, sequential paired openings with colors swapped, one concurrent game, and normalized SPRT bounds 0/3 with 5% type-I/II errors. It snapshots artifacts and writes hashes/log/PGN. Setting a maximum pair count does not ensure a statistical decision. The Stage 2 engine has one search thread and no TT, so it advertises no Threads or Hash options. Dry-run and official compliance are **not** a strength match: no SPRT verdict, Stockfish win rate, or Elo change.

## Known limits & stop point

No tunable selectivity beyond enabling/disabling basic quiescence; no extensions, TT/order/PVS, post-search mate verifier, NNUE or SMP. Evasion-aware quiescence can be expensive in very tactical positions. A depth-zero legal fallback does not advertise a scored iteration. FEN-only searches cannot reconstruct earlier repetitions; `position ... moves` supplies history where available. Resource limits are cooperative, not hard real-time. Physical GUI interactions and tournament strength were not tested. **Stop here; Stage 3 requires explicit approval.**
