# Stage 6: Lazy SMP

Based on `e99a4dead8887a7be2de601ddb9665f39f2cd5a3`. Run `meepo-stage6`; classical evaluation and one search thread are default. No network weights changed. [Stockfish games, resource scaling and limitations](STAGE6-RESULTS.md).

## Design

- The UCI search worker itself searches; requesting N threads starts at most N−1 scoped helpers. Actual N is bounded by available logical CPUs and 16. If the OS denies thread creation, the engine proceeds with fewer workers. OS thread startup/join is included in timed play. Idle engines do not keep search workers alive.
- Each lane owns its board, incremental NNUE state, search path, killers and history. Pre-root game keys are immutable. Helpers rotate the original legal sibling order in the top two plies before applying normal move ordering; no moves are added or removed. Everyone performs independent iterative searches from the same root.
- One four-way TT per engine/Hash budget, **not per thread**. A short mutex critical section per 64-byte bucket on Linux makes key, move, score, depth and flags one atomic publication, including the victim selection. This is not lock-free. Stacks, histories and the model are separate from the hash budget. Legal hint filtering, mate-score conversion by ply, depth/quiescence matching and conservative draw/selection guards remain in force.
- Each visited node, including quiescence, needs one global permit if node-limited. A permitted final leaf may complete. Depth/clock searches maintain local counts and sum them after joining. Workers share the deadline, external stop token and requested-depth completion signal. Setup and move generation are not real-time guarantees.
- Publish only a fully completed full-window root iteration: deepest first, then votes among equally deep moves, then lowest worker ID. Use its score, not an average. A zero-budget or interrupted first iteration returns a legal fallback without a score claim; a terminal position returns 0000. Only one bestmove is emitted, after joining all workers. No separate mate verifier.
- Search kernels do not allocate after setup. OS threads, coordinator handles, UCI parsing and initial memory do allocate. Multi-thread node counts and move choices are schedule dependent; NPS is not Elo.

## Actual tests (Linux)

- **112/112 debug and 112/112 release**, including 42 protocol tests across Stages 2–6. Formatting, Clippy with warnings denied, and five SPRT-harness unit tests passed; the latter do not establish Elo.
- All 14 original perft counts passed unchanged: start 20/400/8,902/197,281/4,865,609; Kiwipete 48/2,039/97,862/4,085,603; rook ending 14/191/2,812/43,238/674,624. Debug make/unmake still validates position, restored state and recomputed hash.
- Independent exhaustive white-max/black-min minimax: three depth-3 positions × two evaluators × 1/2/4 workers. With TT, quiescence, ordering and selective search off, every score and optimal-move membership check passed. Earlier mates in 1/2/3, qsearch, stalemate, repetition/rule-50/material, PVS, null, LMR and check-extension tests passed.
- TT stress used eight concurrent readers/writers of colliding keys, validating whole keys and payloads, signed mate scores at different plies, castling rights and history restrictions. Tests verified all threads share one table but have distinct mutable ordering states.
- Four workers searched Kiwipete with all features and optional NNUE. Every accepted node compared its Zobrist hash and both incremental accumulators/evaluation to full recomputation. Debug counts 7,867 + 8,062 + 8,322 + 8,517; release 8,315 + 8,193 + 8,227 + 8,033. Each summed to exactly **32,768**. **Zero allocator calls inside every worker's actual search kernel**. Independent Python weight-decoder parity: **858/858** against the shipping executable.
- Aggregate UCI node budgets 0/1/12/100/2,048 respected at 1/2/4 threads. Linux observed four live workers and return to idle after stop three times. Tests cover stop, infinite search, subsequent go, option changes, hash resize/clear and ucinewgame without leaked workers or repeated bestmove. Each evaluator produced **128/128** legal moves and **2/2** terminal no-moves against independent python-chess at four threads.
- One-thread classical search reproduced the pinned Stage 4 binary's cold node counts at depths 4/5/6: **8,921 / 25,352 / 157,218**. See the separate results report for measured performance. No promotion to stable.

## Reproduce from board-core

```sh
cargo fmt --all --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline -- --nocapture --test-threads=2
cargo test --locked --offline --release -- --nocapture --test-threads=2
cargo build --locked --offline --release --bin meepo-stage6
python3 tests/test_compare_sprt.py
python tools/stage2_uci_oracle.py target/release/meepo-stage6 --seed 0x5356 --positions 128 --threads 4 --nnue true
python tools/stage2_uci_oracle.py target/release/meepo-stage6 --seed 0x5356 --positions 128 --threads 4 --nnue false
python validation/stage5/parity.py target/release/meepo-stage6 networks/meepo-s5.nnue --mode nnue
```

Python checkers require python-chess. The results report includes match settings, opening pairs, executable fingerprints and replay data.
