# V19: exact reply lookup optimization, not yet stronger than stable at equal time

**Research only.** V19 recorded **0 outright wins, 5 draws, 27 losses** against full-strength Stockfish 19 across two budget rows. The 90% outright-win goal remains unmet. All 112 color-swapped games terminated legally and replayed independently. V19's isolated optimization makes the same V18 fixed-node decisions; its geometric-mean throughput was 4.67% higher on the tested roots. It beat V18 narrowly at equal time, but tied stable Meepo at equal time, missing the frozen >50% gate. Keep stable main unchanged.

## Why the V18 timed losses happened

The initial 64k-node independent Stockfish 19 best-versus-forced-move scan covered all 177 losing-side moves of the three V18 losses to stable (game indices 12, 14, 15, zero-based). Four selected cases were rechecked with 256k nodes per search, using original full move histories and independent UCI new-game searches. A later 512k-node opening recheck on game 12, **after** the V19 panel, resolved an early ambiguity. Negative/budget-dependent cp differences are noisy estimates, not exact minimax values.

| V18 timed loss | Finding | Best teacher move vs played | Approx. regret |
|---|---|---|---:|
| Game 12, White | 13.Re1 after initially balanced position | Qxc6 vs Re1 (512k post-panel) | 156 cp |
| Game 14, White | 31.Rf8; teacher still estimates equality before the move | Re8 vs Rf8 (256k) | 227 cp |
| Game 15, Black | 38...f5 | Kd7 vs f5 (256k) | 162 cp |
| Game 15, Black | 42...Bc4+ | Qb2 vs Bc4+ (256k) | 588 cp |

The original 256k scan's game-12 selection Qxc3 was only 19 cp; deeper follow-up identifies the subsequent quiet 13.Re1 (teacher estimate -46 vs -202 cp) as a likely early contributor, not a proof of a singular cause. At 128k nodes both stable and V18 still chose Rf8 and Bc4+, so extra compute does not automatically repair these defensive errors. On f5, stable found the teacher's preferred Kd7 at 32k and f6 at 128k (46cp estimated regret); V18 persisted with f5 at both budgets. This indicates search/order/evaluation quality, not only throughput. For the three timed losses, V18 vs stable had median reported completed depths 11/11, 10/10, 10/10 and median reported completed-iteration nodes 67,394/73,771, 65,194/66,125, 51,877.5/64,469 (V18 deficits of 8.6%, 1.4%, 19.5%). These node counters do not measure work discarded after the last completed iteration. They are confounded by different positions, not an isolated per-node performance test.

## Conservative exact-order change

With opt-in `fast-replies` (implies V18's `reply-history`), maintain a 64-bit union of active reply destinations in each four-cell row. At an irrelevant destination or empty row the quiet-move scorer can skip piece classification and scanning reply entries. After credit/replacement/decay, refresh the mask. On a mask hit, the existing piece/destination class still verifies the exact score; castling's internal rook-square destination is mapped to the actual king landing square. Memory for the sparse table grows from 12,288 to 18,432 bytes. The original V18 and default builds remain selectable. Same cutoff learning, history, pruning, move generation, time limits, weights and evaluator. No neural training, GPU time or paid compute.

On the 12 predeclared roots (8 different confirmation openings + 4 diagnostic positions), all 24 root/budget comparisons at 32k and 128k had exactly the same reported PV, move, score, completed depth and node count as the frozen V18 binary. Three interleaved 128k runs per engine per root: geometric mean of per-root median wall-time speed ratios **1.046665x** (11/12 faster, median ratio 1.03091x, individual ratios 0.9932–1.1859). Wall time includes UCI communication and new-game reset; no claim of universal throughput, CPU instruction counts, or a depth advantage. Candidate passed the 2% speed gate, and all 24 candidate-feature tests, 23 original reply-history tests, 21 default tests. Start perft depth 5 = 4,865,609 and Kiwipete depth 4 = 4,085,603.

## Match panel

Eight existing repository confirmation openings (no identical V18 final roots), both colors per opening, one thread, 16 MiB Hash, no tablebases or score adjudication. Low-priority pinned logical CPUs 12–15 on one local Intel Core Ultra 7 265K Linux host, same core for each pair. 50ms is a UCI movetime allowance per move, not a tournament clock; same fixed-node request does not mean same work across engines. Stockfish 19 Skill 20, strength limiter off. Small samples, known openings, varied hardware scheduling and engine-specific depth limit generalization; these are not significance-tested Elo claims.

| Candidate | Opponent | Per move | W | D | L | Score incl. half draws | Outright wins |
|---|---|---|---:|---:|---:|---:|---:|
| V19 | stable | 16k nodes | 6 | 6 | 4 | 56.25% | 37.5% |
| V19 | stable | 50ms | 3 | 10 | 3 | 50% | 18.75% |
| V19 | V18 | 50ms | 4 | 9 | 3 | 53.125% | 25% |
| V19 | SF19 | 16k nodes | 0 | 2 | 14 | 6.25% | 0% |
| V19 | SF19 | 50ms | 0 | 3 | 13 | 9.375% | 0% |
| stable | SF19 | 16k nodes | 0 | 0 | 16 | 0% | 0% |
| stable | SF19 | 50ms | 0 | 1 | 15 | 3.125% | 0% |

At 50ms the median reported completed depth against SF19 was 10 for V19 vs 15 for SF19; stable was 11 vs 15 in its control. V19 gained four draws against SF19 over the same-book stable controls, but not a single win. No score is pooled across budgets for Elo, and draws do not count as wins in the stated objective. Direct V19/V18 fixed-node parity precludes claiming fixed-node strength improvements attributable to the lookup alone. V19's 50% timed result against stable fails the preregistration. Recommend keeping the optimization as a tested optional research path and addressing quiet defensive move quality, with an independently held-out tactical/positional test set or better-quality search/evaluation changes, rather than tuning on these four known positions or repeating a large training run prematurely.

## Reproduce

- [Frozen protocol](protocol.md), [opening sequences](openings.txt), [seven raw archived match rows with PGN and compressed telemetry](matches/), [match summary](matches/summary.json).
- [Diagnostic scans, deeper recheck, interleaved parity, tests/hashes and legal replay](verification/). [Diagnostic script](diagnose.py); [post-panel recheck](recheck_first_loss.py); [parity and benchmark script](parity.py).
- Stable source `1113e0da0fbafdc4d8f8b32caa4376baccf7aa81`; V18 source `744eba1c8a5015a2eb8875f3bf9e6cb1d076bd75`; V19 engine source frozen `b937df69a203215a1bdcc89f5a9a6aaaa8646e37`. All three binaries are separately hashed in checks.json and in the match metadata. Use [official Stockfish sf_19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) as a separate binary (not distributed here). No engine weights changed.

On Linux with Rust and python-chess installed, checkout this research branch, replace paths/CPU IDs with suitable local paths/cores (the diagnostic intentionally uses CPU IDs 12–14; adapt to available cores if needed):

```sh
cargo test --locked
cargo test --locked --features reply-history
cargo test --locked --features fast-replies
CARGO_TARGET_DIR=/tmp/meepo19-candidate cargo build --release --locked --features fast-replies
git worktree add --detach /tmp/meepo19-stable-src 1113e0da0fbafdc4d8f8b32caa4376baccf7aa81
CARGO_TARGET_DIR=/tmp/meepo19-stable cargo build --release --locked --manifest-path /tmp/meepo19-stable-src/Cargo.toml
git worktree add --detach /tmp/meepo19-v18-src 744eba1c8a5015a2eb8875f3bf9e6cb1d076bd75
CARGO_TARGET_DIR=/tmp/meepo19-v18 cargo build --release --locked --features reply-history --manifest-path /tmp/meepo19-v18-src/Cargo.toml
SF=/path/to/stockfish19
STABLE=/tmp/meepo19-stable/release/meepo
V18=/tmp/meepo19-v18/release/meepo
V19=/tmp/meepo19-candidate/release/meepo
python3 tools/validate_v19.py
nice -n 15 python3 docs/v19-search/diagnose.py docs/v18-search/matches/v18-stable-50ms.json.gz "$SF" "$STABLE" "$V18" /tmp/meepo19-losses.json
nice -n 15 taskset -c 12 python3 docs/v19-search/parity.py "$V18" "$V19" docs/v19-search/openings.txt /tmp/meepo19-losses.json /tmp/meepo19-parity.json
nice -n 15 python3 tools/v19_pairs.py "$V19" "$STABLE" "$SF" "$V18" docs/v19-search/openings.txt /tmp/meepo19-raw /tmp/meepo19-panel --cpus 12,13,14,15
nice -n 15 taskset -c 12 python3 docs/v19-search/recheck_first_loss.py "$SF" docs/v18-search/matches/v18-stable-50ms.json.gz /tmp/meepo19-first-loss.json
```

All runs must use new output directories/files. Exact node-limited search decisions should be reproducible, but timings and fixed-time games can vary. See checks.json for original binaries used and exact verification results.
