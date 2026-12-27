# Meepo native UCI engine · Stage 6 Lazy SMP

The research executable defaults to classical evaluation and one search thread. Set `Threads` to 2 or 4 to enable parallel search; `Hash` is the total shared table budget, **not per thread**. Select `UseNNUE=true` to try the original Stage 5 model. The stable repository-root engine is separate.

```sh
cargo build --locked --offline --release --bin meepo-stage6
./target/release/meepo-stage6                 # UCI engine for a chess GUI
./target/release/meepo-stage6 bench 6 Threads=4
./target/release/meepo-stage6 bench movetime=250 Threads=2
```

For a manual UCI session: enter `uci`, `setoption name Threads value 4`, `isready`, `position startpos`, then `go movetime 1000`. Wait for `bestmove`; send `quit` when done.

[Stage 6 design, test output and limitations](STAGE6-VALIDATION.md) · [Stockfish results and scaling measurements](STAGE6-RESULTS.md). This research engine is not a promoted release.

# Historical Stage 5 build

The standalone research UCI binary now includes Meepo's own 32-wide quantized, incrementally updated NNUE. It is not a Stockfish network. Everything needed for CPU inference is embedded; no downloaded assets, Python or GPU are needed to **play**.

```sh
cargo build --release --offline --locked --bin meepo-stage5
./target/release/meepo-stage5              # select this executable in a UCI GUI
./target/release/meepo-stage5 bench 5
./target/release/meepo-stage5 bench 5 UseNNUE=false
```

`UseNNUE=true` is the Stage 5 default; set `UseNNUE=false` for the unchanged classical evaluator. Previous stage executables retain their classical defaults. In 200 matched games per build against full Stockfish 19, **both the candidate and the Stage 4 baseline lost all 200**. This branch verifies implementation, not a playing-strength gain. [Stage 5 tests, benchmarks and matches](STAGE5-VALIDATION.md) · [Original model and data provenance](training/README.md). No stable promotion or SMP in Stage 5.

## Historical Stage 4 build

Stage 4 is the single-threaded, dependency-free Rust research engine. Build its **own** UCI executable from this directory (the repository-root binary is the separate stable engine):

```sh
cargo build --release --offline --locked --bin meepo-stage4
./target/release/meepo-stage4 bench 5
```

Select `target/release/meepo-stage4` in your UCI GUI. `PVS`, `CheckExtension`, `NullMove`, `LMR` and `Quiescence` are independently switchable, default on. For an exact Stage 3 control with the same quiescence setting:

```sh
./target/release/meepo-stage4 bench 5 PVS=false CheckExtension=false NullMove=false LMR=false
```

Set `UseTT=false MoveOrdering=false Quiescence=false` as well for the plain fixed-depth minimax baseline. See [Stage 4 tests, performance and actual Stockfish results](STAGE4-VALIDATION.md). **Not promoted to stable; no Elo gain claimed.** At that stage, NNUE and Lazy SMP were not implemented.

## Play or test Stage 3

Build from this directory. Open `target/release/meepo-stage3` as a UCI engine in a chess GUI:

```sh
cargo build --release --offline --locked --bin meepo-stage3
./target/release/meepo-stage3 bench 4
```

Stage 3 is still plain, single-threaded alpha-beta. It adds an optional four-way transposition table, legal static exchange evaluation, two killer moves per ply and a side-specific quiet-history table. UCI defaults: `Hash` 16 MiB (1–256), `UseTT` true, `MoveOrdering` true, `Quiescence` true. Use `setoption name Clear Hash` to clear the table and learned ordering, or `ucinewgame` for a fresh game. Disable both `UseTT` and `MoveOrdering` to run the plain search; also disable `Quiescence` for the fixed-depth minimax comparison. No PVS, extensions, null move, LMR, NNUE or SMP. See [Stage 3 acceptance](STAGE3-VALIDATION.md).

## Stage 2 control

From this directory:

```sh
cargo build --release --locked --offline --bin meepo-stage2
./target/release/meepo-stage2                  # UCI stdin/stdout
./target/release/meepo-stage2 bench 3          # fixed positions; search nodes and NPS
```

For example, send these commands to the running binary (or configure its path in a UCI GUI):

```text
uci
isready
position startpos moves e2e4 e7e5
go depth 3
```

Wait for `bestmove` before sending `quit`. A GUI can send `stop` during search and `isready` without stopping it. `go depth`, `go nodes`, `go movetime`, side clocks/increments/`movestogo`, and `go infinite` are supported. Positions can be supplied as six-field FENs with optional legal move lists. An invalid position command leaves the previous board and history intact. Set `setoption name Quiescence value false` to compare plain fixed-depth alpha-beta with full minimax.

### What is searched

- One centipawn evaluation, `evaluate(&Position)`, positive for the side to move. Material and original color-relative piece-square tables are blended by remaining non-pawn material. No trained weights.
- Single-threaded iterative deepening with full-width negamax alpha-beta in the Stage 1 move generator's order. The UCI input thread is separate so controls stay responsive; this is **not** parallel search.
- At the horizon, quiescence includes captures (including en passant) and all promotions. In check there is no stand pat, so quiet blocks and escapes are included. Legal checkmate/stalemate takes precedence over rule draws. There is no post-search mate verification pass.
- The draw policy treats a claimable threefold or 100 halfmoves as drawn. Repetition uses legally relevant position keys from game history plus the search path, not a count inferred from the FEN clock. A FEN contains no pre-FEN move history. Material draws include bare kings, a single bishop/knight, and bishops restricted to one square color. This is not a general solution for every locked dead position.
- Main search is limited to 64 plies; a 96-ply absolute guard aborts an overly long quiescence branch and discards the incomplete iteration. Cancellation/time/node exhaustion never publishes the unfinished iteration. If depth one could not complete, use the first legal move (depth 0, no scored iteration reported via UCI); checkmate/stalemate instead returns `0000`. Limits are polled at node boundaries; setup, one move generation and protocol I/O are not hard real-time operations.
- Once board lookup tables are initialized, search uses a bounded key path and fixed move lists per ply. I/O, command parsing and creation of a worker take place outside recursive search. Bench counts actual visited search nodes across all iterations (not perft leaves); NPS depends on hardware and load.

See [exact Stage 2 verification](STAGE2-VALIDATION.md) for test and benchmark observations. No transposition table, PVS, move ordering heuristics, check extensions, null move, reductions, NNUE or Lazy SMP have been added.

## Reproduce the board-core checks

From this directory:

```sh
cargo fmt --all --check
cargo clippy --offline --locked --all-targets -- -D warnings
cargo test --offline --locked -- --nocapture            # optimized test build WITH debug assertions
cargo test --offline --locked --release -- --nocapture  # shipping semantics
cargo build --release --offline --locked
target/release/meepo-perft 5
target/release/meepo-perft 4 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1'

# Optional test-only dependency: Python 3.12 with chess==1.11.2.
python tools/oracle.py
python tools/oracle.py --seed 0xA73C09 --games 128 --plies 144

# Regenerate and check original magic multipliers independently.
rustc -O tools/generate_magics.rs -o /tmp/meepo-magic-gen
/tmp/meepo-magic-gen | cmp - src/generated_magics.rs
```

The CLI accepts a depth from 0 through 8, optionally followed by a single quoted six-field FEN. The `oracle` subcommand consumes one FEN per input line and returns a depth-two count, tab, and legal UCI-coordinate moves; this is test plumbing, **not** the UCI protocol.

## Design

- A1 is square 0; H8 is square 63. Twelve piece bitboards, two aggregate occupancies and a 64-entry mailbox are kept in sync.
- Original, reproducibly generated unsigned-multiply magic tables cover 102,400 rook and 5,248 bishop blocker subsets. Initialization builds each table once. A separately written between-squares oracle checks all 107,648 entries, with off-mask occupancy both cleared and filled.
- A move packs two 6-bit square indices and a 4-bit flag into two bytes. A stack-local 512-entry list has headroom even for syntactically constructed positions: the FEN reader limits each side to sixteen pieces; no one piece generates more than 27 pseudo-moves. Promotion choices are emitted separately.
- Perft filters pseudo-moves by the king's safety **after making them**, even at the last ply. Castling checks the origin and transit square separately; en passant removes the captured pawn before testing king safety.
- Release undo saves irreversible metadata, the previous key and captured piece (at most 24 bytes). Inverse moves restore piece placement. Debug builds independently derive bitboards/occupancy and hash after every make and unmake, then compare the restored whole position to its saved pre-move snapshot.
- Piece and state changes update an incremental Zobrist key. Clocks are stored but not part of repetition identity. The key includes an en-passant file only when a legally usable capture exists (not when every capture exposes the king).
- Sliding tables allocate once during setup. After setup, legal generation and recursive perft use fixed stack space per ply and perform no heap allocation. This is tested using a counting allocator. No search loop exists in Stage 1.
- FEN rejects malformed input, missing/extra kings, excess material, back-rank pawns, inconsistent castling/en-passant, invalid clocks and a side that has just left itself in check. This is local validation, **not** proof an arbitrary position is historically reachable. Clock counters saturate at `u32::MAX`. Orthodox chess only, no Chess960. Perft counts moves, ignoring repetition and claimable draws as intended.

## Stage 1 evidence

Verified on Linux x86-64 with Rust 1.100.1. All expected values were fixed before the tests ran; none were changed.

| Position | d1 | d2 | d3 | d4 | d5 |
|---|---:|---:|---:|---:|---:|
| Standard start | 20 | 400 | 8,902 | 197,281 | 4,865,609 |
| Supplied Kiwipete | 48 | 2,039 | 97,862 | 4,085,603 | not requested |
| Supplied rook endgame | 14 | 191 | 2,812 | 43,238 | 674,624 |

Debug-assertions and release profiles each passed **14 tests** (13 library, 1 allocator); rustfmt and Clippy with warnings denied passed. The seeded board-state test made and unwound **3,666 legal moves**, checking complete state after each undo. The new double-push test checks the target after both colors push, before any reply is made: the unchanged perft tests caught an incorrect target during development.

The independent Python oracle compares exact legal move lists, duplicates and all depth-two leaf counts, not just the number of legal moves. Python 3.12.13, python-chess 1.999 (chess 1.11.2):

| Seed | Positions | Legal moves | Depth-2 leaves | Mismatches |
|---|---:|---:|---:|---:|
| `0x4d4545504f3233` | 1,984 | 41,037 | 1,049,877 | 0 |
| Holdout `0xA73C09` | 5,095 | 100,972 | 2,443,026 | 0 |

The runs reuse curated positions; their counts are not additive as unique positions. A further local Stockfish 19 perft comparison agreed on the three supplied deepest depths and two extra reference positions (422,333 and 2,103,487 at depth four). These are rule tests, **not matches**. Example warm release observations were 61.2M perft leaves/s (start d5), 58.4M (Kiwipete d4), and 41.4M (rook endgame d5). These are single-host observations, not search NPS or strength evidence.

## Original stage gates (Stages 1–5 built; stop before Stage 6)

1. **Board and perft:** delivered in Stage 1.
2. **Plain search, evaluation and UCI:** one side-to-move `evaluate(position)` with material/PST; iterative deepening, plain negamax alpha-beta, basic quiescence and UCI. Establish a plain minimax comparator with TT, quiescence and selective features off. Implement history-aware draw logic (threefold, 50-move, insufficient material), distinguish mate from draw, and guarantee a legal timeout fallback and the last fully completed iteration. Add mate-in-1/2/3, stalemate, repetition, timeout, counting-allocator and deterministic fixed-depth search-bench tests. A TT key alone is not a draw detector. Stop for approval.
3. **TT and ordering:** store depth, bound, score and best move. Normalize mate scores by ply on both store and probe, exercise different plies, and avoid history-dependent cutoffs. Order TT move, winning captures/promotions (SEE and MVV-LVA), killers, history, losing captures. Use the separate fastchess SPRT two-build comparison with paired colors, a fixed opening suite and equal resources. Stop for approval.
4. **PVS and guarded selectivity:** separately commit and make switchable PVS and each of the four safety rules. (a) Extend checked nodes by one ply with a safe absolute ply limit. (b) No null move in check, in PV, twice consecutively or without non-pawn material; no unverified mate scores from null. (c) Reduce only quiet, non-checking moves outside check; smaller reductions in PV or when attacking the king zone; retry full depth if alpha is exceeded. (d) At checked qsearch nodes, forbid stand pat, search every legal evasion and detect mate; otherwise search captures and promotions. No post-search mate verifier. Test each toggle against the non-selective baseline and stop for approval.
5. **NNUE:** ask the owner about the network, license and training data before starting. Incremental accumulators must agree with full rebuilds across special-move paths; keep the evaluation interface unchanged. Stop for approval.
6. **Lazy SMP:** validate single-thread reproducibility, safe shared TT behavior and production resource constraints; compare strength using SPRT before any Elo claim. Stop for approval.

At **every** stage: report exactly what ran, give known limits, and wait for explicit approval. Do not promote the research engine to stable because a perft test or isolated tactical test passed. No Stockfish win rate or Elo gain is asserted.
