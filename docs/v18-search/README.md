# V18: a small conditional reply table helps some quiet positions, not clock strength

**Research only.** Full-strength Stockfish 19: **0 wins, 6 draws, 26 losses**, 0 incomplete across the two predeclared budget rows. **0% outright wins**, not 90%. Relative to unchanged stable Meepo, the candidate scored 53.125% at equal nodes but only 40.625% at equal movetime, failing the predeclared gate. Do not promote. The fixed-time pilot is small, so it does not prove statistical inferiority either.

## What changed

An optional 12 KiB (plus a small per-ply path stack) quiet-response table tracks the previous opposing piece/destination and side. A real quiet beta cutoff increases that reply's weight in a four-slot row and decays alternatives in the same context. Its score only orders otherwise ordinary quiets beneath TT moves, tactics and killer moves. Castling uses the king's landing square and promotions label the promoted piece. Null probes and quiescence do not consult/update reply weights. The table resets at the start of each search; no change to pruning thresholds, evaluation, time management, default feature list, or training. This is an original implementation, not imported engine code. No GPU jobs.

## Color-swapped match results

One thread, 16 MiB Hash, eight predetermined openings played twice with colors reversed in each row. Full Skill 20, strength limiting off, no tablebases configured. No game artificially won on time or score. All 96 games reached a legal outcome, including claimable draws. Each opening pair stays on a single CPU for both players. Fixed-node budgets mean the same UCI request, not identical work in different engines. 50ms means per-move allowance, not a tournament clock. Pilot size, repeated opening set, engine node semantics and host scheduling limit generalization; do not pool these budgets to estimate Elo.

| Candidate | Opponent | Budget/move | W | D | L | Score incl. half-draws | Outright wins |
|---|---|---|---:|---:|---:|---:|---:|
| V18 | stable | 16,000 nodes | 5 | 7 | 4 | 53.125% | 31.25% |
| V18 | stable | 50 ms | 0 | 13 | 3 | 40.625% | 0% |
| V18 | SF19 | 16,000 nodes | 0 | 4 | 12 | 12.5% | 0% |
| V18 | SF19 | 50 ms | 0 | 2 | 14 | 6.25% | 0% |
| stable | SF19 | 16,000 nodes | 0 | 2 | 14 | 6.25% | 0% |
| stable | SF19 | 50 ms | 0 | 1 | 15 | 3.125% | 0% |

V18 drew three more SF19 games than the matched stable controls, but did not win any. At 50 ms vs SF19, median reported depths were 10 for V18 and 15 for SF19, versus 11 and 15 in the stable/SF19 control. Depth is engine-specific. The timed result against stable matters more than a favorable offline diagnostic.

## Diagnostic and correctness checks

Replayed the five previously diagnosed V16 stable **development** quiet-error positions; these are known cases, not an independent validation set. At 32,000 nodes, stable vs V18 average teacher-measured move regret was 82.2 vs 45.2 cp; at 128,000 it was 37.0 vs 0.0 cp. V18 chose Nf3 in the previously persistent quiet-defense case at 128k. The high-budget candidate matched the teacher's first choice on four of five; one different move received an equal-or-better fixed-budget score (negative regret clamped to zero). These comparisons are approximate, not proof of best moves.

23 tests passed with the candidate feature, 21 with default. Both engines returned 4,865,609 start-position legal nodes at depth 5, and 4,085,603 in Kiwipete at depth 4. With the feature disabled the four depth-11 benchmark move/score/PV/node lines exactly matched stable. The candidate changes the search tree: depth-11 453,844 vs 638,250 nodes. Median of three noninterleaved short elapsed measurements: 0.247s vs 0.340s, not a general performance or strength claim. All PGNs and raw JSON independently replayed legally, with correct colors, openings, outcome and budgets. Raw telemetry and artifacts are linked below.

Next experiment, if separately approved: diagnose the three 50ms losses against stable under deeper, fixed-node reference searches; check whether a quickly learned quiet reply overshadowed a necessary alternative. Do not retune on these same eight openings and claim a holdout gain.

## Evidence and reproduction

- [Protocol frozen before matches](protocol.md), [eight opening sequences](openings.txt).
- [Six-row match summary and engine hashes](matches/summary.json), [PGNs and compressed raw per-move data](matches/).
- [Build, tests, exact perft, raw bench output](verification/checks.json); [independent replay](verification/replay.txt).
- [Stable diagnostic](verification/v16-stable.json), [V18 diagnostic](verification/v16-candidate.json); [fixed-node comparison script](verification/compare.py) and [original V16 development fixture](verification/v16-development.json.gz).
- Stable source `1113e0da0fbafdc4d8f8b32caa4376baccf7aa81`; candidate source froze at `744eba1c8a5015a2eb8875f3bf9e6cb1d076bd75`. Local stable and SF19 hashes exactly match the previously recorded V16 binaries. Official SF19 is a separate UCI process obtained from [Stockfish's sf_19 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19); no Stockfish binaries, source or neural weights in this change.

From the V18 research branch on Linux with Rust, Python with python-chess, and your own official Stockfish 19 binary:

```sh
cargo test --locked --features reply-history
CARGO_TARGET_DIR=/tmp/meepo18-candidate cargo build --release --locked --features reply-history
# Use a fresh, nonexistent directory for this detached stable worktree.
git worktree add --detach /tmp/meepo18-stable-source 1113e0da0fbafdc4d8f8b32caa4376baccf7aa81
CARGO_TARGET_DIR=/tmp/meepo18-stable cargo build --release --locked --manifest-path /tmp/meepo18-stable-source/Cargo.toml
python3 tools/validate_v18.py
# Replace path to SF19 and freely available CPU IDs. Two output directories must not already exist.
python3 tools/v18_pairs.py /tmp/meepo18-candidate/release/meepo /tmp/meepo18-stable/release/meepo /path/to/stockfish19 docs/v18-search/openings.txt /tmp/meepo18-raw /tmp/meepo18-panel --cpus 12,13,14,15
gzip -dc docs/v18-search/verification/v16-development.json.gz > /tmp/meepo18-v16-fixture.json
python3 docs/v18-search/verification/compare.py --fixture /tmp/meepo18-v16-fixture.json --engine /tmp/meepo18-candidate/release/meepo --teacher /path/to/stockfish19 --output /tmp/meepo18-v16-diagnostic.json
```
