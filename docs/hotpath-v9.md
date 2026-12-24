# Meepo v9: behavior-preserving throughput research

This branch is based on exact v5 source commit 1113e0da0fbafdc4d8f8b32caa4376baccf7aa81, not experimental v7/v8 search. Default policy and Akimbo weights are unchanged. The combined optional feature build delivered another genuine Stockfish 19 checkmate, but 90% wins remains unmet.

## Profile first

Optional hotpath build instruments real release search with inclusive scoped timers, events and a transparent System allocator wrapper. Nested durations include measurement overhead, so cannot be summed as independent elapsed-time fractions. Allocation totals include PV-report formatting and exclude table setup. Instrumentation is never used in timed matches.

Four depth-9 positions: all v5 scores/PVs and 128,489 nodes reproduced.

| Area | Calls | Inclusive measured ms |
|---|---:|---:|
| Score cache incl. compute | 109,769 | 254.0 |
| Neural evaluation | 57,196 | 197.9 |
| Neural feature deltas (nested) | 114,392 | 154.3 |
| Neural output dot (nested) | 114,392 | 21.0 |
| Move sort | 63,846 | 55.1 |
| Full-list generation | 44,834 | 49.6 |
| Tactical-list generation | 42,840 | 27.6 |
| Board play | 280,970 | 36.3 |
| Board clone | 280,970 | 24.0 |
| TT read | 47,179 | 37.4 |
| Quick has-legal check | 81,490 | 4.9 |

52,573 score-cache hits, 57,196 misses, 527,299 feature-row changes. 23,561 reverse-futility returns and 263 null cutoffs motivated avoiding full lists. Neural refresh cost motivated the independent row kernel.

## Three independent native Rust optimizations

- **move-stack:** 64 inline Move slots and checked heap fallback, same legal generator batches, order, stable sort and tie semantics. No unchecked indexing or dropped moves. Explicit 220-move fallback unit test.
- **defer-legal:** delay full-list generation until search actually needs it; verify legal existence before RFP or null probe. Qsearch shares legal-existence detection with existing tactical groups, retains terminal and draw precedence, and checks legality before stand-pat/max-ply returns. No searched move removed or pruning threshold changed.
- **avx2-row:** runtime CPU-guarded direct row-wise wrapping-i16 original arithmetic with scalar fallback; safe fixed-array loop compiled for AVX2. Existing output-dot SIMD unchanged. No new copied code, weights or v6 fused update. Compiled code uses AVX2 vector loads/arithmetic.

All five candidate configurations (three isolated, combined, stack+defer) matched v5 on all four depth-10 positions (312,474 nodes, identical scores/PVs) and 38 fixed-node legal test positions, including castle/EP/promotion/evasion. Combined also passed 4,096/4,096 independent Akimbo integer evaluations, 64 perft comparisons/334,046 leaves, start perft 5 = 4,865,609, and 12/12 independent mate-in-two. Terminal null-bestmove and repetition fallback verified. All-feature/portable classical feature tests and strict clippy passed. Isolated row kernel produced 20,000 identical cached evaluator outputs on every benchmark run.

## Algorithmic operation counts

Four identical depth-9 trees:

| Count | Baseline | All three | Stack+defer |
|---|---:|---:|---:|
| Allocations | 88,346 | 676 | 676 |
| Reallocations | 4,672 | 40 | 40 |
| Requested bytes | 8,955,196 | 241,804 | 241,804 |
| Full-list generations | 44,834 | 21,010 | 21,010 |
| Quick legality checks | 81,490 | 63,113 | 63,113 |

Allocation calls fall 99.2%, full generation calls 53.1% on this exact workload. Board clone/played tree stays the same; no claim to have eliminated all engine allocations.

## Uninstrumented timing

Randomized interleaved fixed-depth CPU and wall-time repetitions, same CPU within each session, identical score/PV/node results. CPU seconds are child user+system time. Paired ratio compares CPU cost per repeat to its v5 control.

| Batch | Build | Median CPU s | Median paired CPU ratio | Faster repeats |
|---|---|---:|---:|---:|
| 1: CPU0, 5 | meepo-v5-release | 0.699 | 1.000 | 0/5 |
| 1: CPU0, 5 | meepo-v9-stack | 0.497 | 0.724 | 5/5 |
| 1: CPU0, 5 | meepo-v9-defer | 0.464 | 0.638 | 5/5 |
| 1: CPU0, 5 | meepo-v9-row | 0.492 | 0.648 | 4/5 |
| 1: CPU0, 5 | meepo-v9-combined | 0.434 | 0.654 | 5/5 |
| 2: congested CPU6, 5 | meepo-v5-release | 1.128 | 1.000 | 0/5 |
| 2: congested CPU6, 5 | meepo-v9-combined | 1.691 | 1.978 | 1/5 |
| 2: congested CPU6, 5 | meepo-v9-stackdefer | 1.250 | 1.075 | 1/5 |
| 3: CPU0, 7 | meepo-v5-release | 0.926 | 1.000 | 0/7 |
| 3: CPU0, 7 | meepo-v9-stack | 0.777 | 0.827 | 5/7 |
| 3: CPU0, 7 | meepo-v9-defer | 0.513 | 0.663 | 6/7 |
| 3: CPU0, 7 | meepo-v9-combined | 0.740 | 0.843 | 5/7 |
| 3: CPU0, 7 | meepo-v9-stackdefer | 0.962 | 1.039 | 3/7 |


Defer-only most consistently improved the repeated same-core timing: 5/5 and 6/7 faster, median matched-repeat CPU ratios .638 and .663. That indicates roughly 1.5× throughput on this benchmark/CPU, not a universal promise. All-three improved the first and third CPU0 session but was slower on congested CPU6. Stack+defer did not substantiate stable timing gains. Isolated 20,000-position row refresh was slower (0.204 versus 0.150 CPU s median), despite exact mathematical parity and a favorable initial depth timing. No stable generalized speed claim from mixed samples; exact operation-count reductions are most reproducible.

## Actual game outcomes

Genuine official full-strength Stockfish 19, Skill Level 20, UCI_LimitStrength false, asset SHA-verified. Both players use equal fixed milliseconds, one search worker and 16 MiB hash, on the same pinned CPU per pair. Colors reverse for each predetermined opening, no book/tablebases/score/time adjudication. All 64 completed games independently replayed and board-rule outcomes stored. Draws do not count as wins.

| Features | Opponent | ms | W | D | L | Unfinished | PGN |
|---|---|---:|---:|---:|---:|---:|---|
| all three | Meepo v5 | 50 | 4 | 9 | 3 | 0 | [v9-combined-v5](matches-v9/v9-combined-v5.pgn) |
| all three | Stockfish 19 | 50 | 1 | 3 | 12 | 0 | [v9-combined-sf](matches-v9/v9-combined-sf.pgn) |
| stack + defer | Meepo v5 | 100 | 2 | 7 | 7 | 0 | [v9-stackdefer-v5](matches-v9/v9-stackdefer-v5.pgn) |
| stack + defer | Stockfish 19 | 100 | 0 | 1 | 15 | 0 | [v9-stackdefer-sf](matches-v9/v9-stackdefer-sf.pgn) |


The all-three 50-ms SF19 screen produced 1W/3D/12L. Meepo playing White closed an English opening with **48.Rh6#**, genuinely replayed as a board checkmate. [Replay the second verified Meepo Stockfish-19 victory](matches-v9/second-stockfish19-win.pgn). This is 6.25% wins in a small sample, nowhere near 90%. The stack+defer 100-ms screen was negative with zero SF wins. Different configurations, openings and time controls are separate results. Exact executable SHA-256s and traces are in the [index](matches-v9/index.json).

A smaller predeclared eight-game-per-opponent defer-only screen was attempted but the cloud executor disconnected before complete match files were saved. It is not scored, and it is not used to make a playing-strength claim. First four predetermined opening lines are retained as files for a reproducible retry. No cherry-picking or deletion of completed full evidence.

## Reproduce

    cargo test --locked --features move-stack,defer-legal,avx2-row
    cargo test --locked --all-features
    cargo test --locked --no-default-features --features move-stack,defer-legal,avx2-row
    cargo clippy --locked --all-targets --all-features -- -D warnings
    cargo build --release --locked --features hotpath
    ./target/release/meepo bench 9
    cargo build --release --locked --features defer-legal
    cargo build --release --locked --features move-stack,defer-legal,avx2-row

Save independent executables between builds. For playing matches use **only uninstrumented** release binaries:

    python tools/verify_hotpath.py ./v5 exact.json ./defer ./combined
    python tools/bench_hotpath.py timings.json ./v5 ./defer ./combined --depth 10 --repeats 7
    python tools/bench_refresh.py ./v5 ./row refresh.json --count 20000
    python tools/benchmark_pairs.py ./combined ./stockfish19 tools/openings-neural.txt match.json --ms 50

Pin timing tests to the same CPU, e.g. taskset -c 0 on Linux, and avoid simultaneous timed work on that CPU. Optional --cpus distributes separate same-CPU opponent pairs. No unrelated engine source/weights added.

## Decision

Opt-in throughput research, especially defer-legal; established classic feature set stays default. The algorithmic allocation savings and new genuine win are meaningful, but the WDL evidence remains small and mixed. Neural feature refresh dominates scoped baseline work. The larger next direction is a carefully validated per-ply lazy feature delta/undo architecture, richer threat/pawn features and much more independent training data, rather than rewriting proven cozy-chess move legality or further blind allocator knobs.
