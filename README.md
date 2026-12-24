# Meepo Chess Engine

Meepo is a playable, headless Rust chess engine. It uses its own search and the MIT-licensed, pretrained Akimbo v1.0.0 evaluation network on top of the MIT-licensed `cozy-chess` legal move generator. Use the terminal board to play a game, connect the UCI executable to a chess GUI, or call the Rust library from a server. The binary embeds the weights. No opening book, runtime downloads, network service or GPU are needed.

**Strength:** this is an initial, single-search-thread engine, not a Stockfish replacement. Perft measures rules correctness; nodes per second measures throughput. Neither measures Elo.

## Build and play

Install a Rust toolchain and a native linker (e.g., Visual Studio C++ Build Tools on Windows). From the clone:

```sh
cargo build --release --locked
cargo run --release --locked -- play 5
```

You play White. Enter `e2e4` and Meepo prints its reply and the new board. Castling is `e1g1` or `e1c1`; promotions need a suffix, e.g. `a7a8q`. Type `quit` to exit. The number after `play` sets the search depth in plies. For faster replies, try 3.

To use a GUI, register **target/release/meepo** (Windows: **target\release\meepo.exe**) as a UCI engine. Run it without arguments for UCI over stdin/stdout. Example interactive session, one command per line:

```text
uci
isready
position startpos moves e2e4 e7e5
go movetime 1000
```

After `bestmove`, send a new position or `quit`. Supported: `ucinewgame`, `position startpos|fen … [moves …]`, `go depth|nodes|movetime|infinite`, clock controls `wtime/btime/winc/binc/movestogo`, legal root restrictions `searchmoves`, `stop`, and `isready` while thinking. Options: `Hash` (1–256 MiB), `Clear Hash`, `Move Overhead` (ms). Not implemented: pondering, Chess960, tablebases, or parallel search.

## Selective-search research (v8 branch)

Set UCI Search Refinement to classic, singular, adaptive or correction to select independent research modes. Classic remains the default and changing mode clears the TT and online correction state. Optional Search Stats shows per-search invocation counters; meepo bench 9 singular provides a deterministic diagnostic. Combined non-classic root/refinement policies are not validated.

The singular extension improved selected tactical diagnostic move quality, but did not establish general match strength or wins against SF19. All variants remain opt-in. See [v8 results](docs/selective-search-v8.md) and the previous v7 root research below.

## Root analysis research (v7 branch)

UCI now supports bounded `MultiPV` (1–16), legal `go searchmoves`, optional `Root Trace`, and independently selectable `Root Policy` experiments. The default `classic` policy remains Meepo 0.2.0's established search. `ranked`, `review`, and `challenge` are **experimental**, not claimed superior to Stockfish. See [measured root-analysis evidence](docs/root-coverage-v7.md) for exact outcomes.

```text
setoption name MultiPV value 3
setoption name Root Trace value true
position startpos
go nodes 100000 searchmoves e2e4 d2d4 g1f3
```

With MultiPV or a root filter the separate root-search path is used (full-depth ranked analysis for MultiPV). Unrestricted single-PV classic tracing observes the same established search, not a different policy. MultiPV reports available complete lines only, ranked by the engine's internal selective search score. Root Trace (default off) adds per-move depth, nodes, probes, score and bound to UCI; leave it off for timed benchmarks.

## Current version: 0.2.0

The default now embeds [Akimbo v1.0.0's MIT-licensed, self-play-trained evaluation network](third_party/akimbo/README.md) in Meepo's native Rust search. This is not a Stockfish wrapper and the network is **not** Meepo-trained. For the 50 ms and 250 ms color-paired results against Stockfish 19, including every game and the first recorded checkmate, see [match evidence](docs/strength-iteration-5.md). Meepo remains far short of 90% outright wins.

Use `cargo build --release --locked --no-default-features` for the handcrafted evaluator. `--features nnue` selects the independently trained research network; `--features fitted` selects the fitted evaluator unless `nnue` is also selected.

## Earlier iteration: experimental neural research

A compact king-conditioned, quantized, incrementally updated neural model and CPU trainer now work end to end. The independent corpus grew to 44,280 positions; Rust inference matches 256/256 exported integer scores, and incremental evaluation is 3.25× faster than full neural refresh. **The trained model lost to current Meepo (0W/5D/11L at 50 ms), so classical remained the default in iteration 4.** Neural vs full Stockfish 19 was 0W/1D/15L; the requested 90% outright win rate remains unmet. To explore the research build use `cargo build --release --locked --features nnue`. See [architecture, training and evaluation evidence](docs/nnue-research.md) and [machine-readable results](docs/nnue-results.json).

### Previous validated search iteration

The third iteration adds a hash-budgeted static-evaluation cache and guarded selective pruning. The iteration-3 search visited 72% fewer nodes at depths 6 and 7 on the fixed suite and median depth-6 elapsed time fell from 494 to 183 ms. It won 22, drew 16 and lost 10 comparisons against the previous Meepo over three sample budgets. **It still won zero of 32 paired games against Stockfish 19** at equal 25/50 ms. The 90% outright-winning goal is not met. See the [strength research report](docs/strength-iteration-3.md) for exact settings, results, independent supervision/fit methodology and limitations. The fitted evaluator is an optional experimental Cargo feature, not the default or a trained NNUE.

### Previous iteration

The iteration-2 build added guarded null-move search and elementary endgame conversion. Compared with the first published baseline, it reduced the four-position depth-6 search from 516,058 to 488,673 nodes with unchanged scores, and converted 13/24 seeded bare-king positions instead of 3/24. Whole-game paired matches were mixed (better in a 12 ms sample, worse at 16,000 nodes). See the [reproducible measurements and limitations](docs/strength-iteration-2.md) before drawing performance or Elo conclusions.

## Inside

- **Rules** (`src/game.rs`): legal bitboard generation from cozy-chess, standard castling translation, en passant including pinned-pawn cases, all four promotions, checkmate/stalemate, common dead-material positions, and threefold/fifty-move draw handling. For search and the terminal client, claimable draws are taken immediately. A bare FEN cannot encode past repetitions: pass the move history. Boards are copied before search moves; no mutable undo stack is shared.
- **Search** (`src/search.rs`): iterative deepening, principal-variation alpha-beta search, aspiration windows, quiescence with all legal check evasions, conservative late-move reductions with verification on alpha raises, guarded shallow futility and quiescence delta pruning, hash-budgeted static-evaluation cache, guarded null-move fail-high probes isolated from legal repetition and TT score bounds, TT-first ordering, capture/promotion priority, killers and quiet history. Zobrist board keys normalize uncapturable en-passant rights. TT score reuse also checks reversible history/clock context; near-mate scores are normalized across ply. If interrupted, return the last complete iteration or a legal fallback.
- **Evaluation** (`src/pretrained.rs`): cached king-bucketed Akimbo inference, runtime AVX2 or portable scalar kernels. Optional handcrafted evaluation (`src/eval.rs`): tapered opening/endgame material and formula-based piece-square terms; passed, doubled, isolated and supported pawns; mobility, bishop pair, open rook files, king shelter, threats near the king, endgame centralization and bare-king conversion guidance (not tablebase-perfect play).
- **Integration**: `game::position`, `game::status`, `game::parse_move` and `search::search` are public. A UCI process owns one active game analysis. For concurrent web games, use a bounded process pool, send each job its position and move history, and enforce time/node/memory limits. This repo does **not** ship a hosted game, authentication or matchmaking.

## Verify

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo run --release --locked -- perft 5
cargo run --release --locked -- bench 6
```

Known checks: opening depth 5 = **4,865,609** legal leaves; Kiwipete depth 4 = **4,085,603**. Tests include four special-move perft positions; castling through check, pinned en passant, underpromotion, hash/FEN round trips, draw/mate precedence, tactics, node limits, live UCI cancellation and terminal play.

Optional supervised evaluation research uses `meepo features`, `tools/generate_training.py` and `tools/fit_evaluation.py` to regenerate and fit independent teacher-labelled legal positions. See the research report before building with the non-default `fitted` feature.

Optional independent verification uses `python-chess` only as a test referee. Install it in an isolated virtual environment. Supply your own separately installed reference executable:

```sh
python -m pip install python-chess==1.999
python tools/verify_reference.py ./target/release/meepo --positions 64
python tools/verify_reference.py ./target/release/meepo --reference /path/to/stockfish --nodes 1500
```

Use `--movetime-ms 100` instead of `--nodes` for equal fixed time. `--openings path.txt` supplies a larger set, one UCI move sequence per line. Each opening is played twice at swapped colors; games that reach the 300-ply cap without a rules result are reported unfinished, not scored as draws. Other engines may count search nodes differently.

**First published baseline** (x86-64 Linux, Rust 1.88 release): independent perft matched 64 seeded positions, 334,046 leaves. Four depth-6 search positions visited 516,058 nodes. A stable stack-based move-ordering fast path preserved those nodes; five interleaved single-core runs reduced median elapsed time from 462 to 387 ms on the test host. This is a runtime measurement, not a playing-strength gain. A four-game smoke match vs Stockfish 15.1, one thread/16 MiB each and 1,500 nodes/move, scored **0 wins, 1 draw, 3 losses**. Four games do not establish an Elo rating.

## Path to a stronger engine

1. **Freeze a baseline.** Record both commits, exact compiler flags, hardware, settings, seeded openings and color pairs. Use a held-out tactical/endgame suite plus node and wall-clock budgets. Aggregate W/D/L and paired outcomes over hundreds or thousands of games; predeclare an Elo interval and statistical stopping rule before promoting changes.
2. **Improve search in isolated experiments.** Test refined capture ordering, additional verification and guards for null-move pruning, staged move generation and tuned reductions. Gate on mate/evasion and zugzwang regressions, then the match suite. Never infer Elo from lower node counts.
3. **Train an original NNUE.** Generate diverse legal self-play positions with provenance, split by whole games/opening families, and train a small king-aware sparse network. Keep the classical evaluator as baseline. Compare full vs incremental accumulators on special moves, check integer inference against training outputs, measure CPU throughput, and accept only after held-out matches. The experimental independent model and an attributed third-party default are now included.
4. **Scale after single-thread strength is measured.** Compare optional shared-TT parallel search at 1/2/4 workers under equal wall time and memory; test safe publication, cancellation, and oversubscription. Run web games as isolated bounded jobs rather than assigning all available cores to each game.

## References and licensing

These projects informed the design comparisons, not the source code:

- [Stockfish](https://github.com/official-stockfish/Stockfish): UCI separation, NNUE and the Fishtest validation model.
- [Triumviratus](https://github.com/Tors3/Triumviratus): bitboard alpha-beta engine, bench and profile-guided builds.
- [Reckless](https://github.com/codedeliveryservice/Reckless): Rust UCI engine, configurable hash, bench/perft and OpenBench testing.
- [Pawnocchio](https://github.com/JonathanHallstrom/pawnocchio): comparison point for alpha-beta with a trained neural evaluator.
- [GaiaChess](https://github.com/jromang/gaiachess): Rust PVS, aspiration windows, late-move reductions, and parallel-search design.

No reference engine search, opening book or upstream executable is bundled. The explicitly attributed Akimbo v1.0.0 model is the only third-party neural weight file. Runtime dependencies are [cozy-chess and cozy-chess-types](https://github.com/analog-hors/cozy-chess), pinned in Cargo.lock; see [their MIT notice](THIRD-PARTY-LICENSE-cozy-chess.txt). That notice applies to those dependencies, not to Meepo's original sources.
