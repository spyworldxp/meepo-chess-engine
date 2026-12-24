# Meepo v7: root coverage and verification research

The project now has actual interactive analysis, not just a single best move: bounded MultiPV, legal searchmoves and per-root coverage tracing. The classic playing policy remains the default. No experimental policy achieved the requested 90% outright win rate against full-strength Stockfish 19.

## What was built (native Rust)

- `setoption name MultiPV value N` (1–16, further limited by legal root moves); complete ranked scores/PVs are reported only after full root iteration. With MultiPV above 1, no root reductions are applied. These are exact/upper etc. in the engine's selective-search terms, not mathematical perfect minimax values.
- `go nodes 100000 searchmoves e2e4 d2d4 g1f3` filters the root only. It requires at least one legal move, rejects invalid coordinates, deduplicates, supports arbitrary order among other supported `go` arguments, and never stores a filtered root TT bound. Full legal child searches retain v5's time, node, draw and context safeguards. A zero-node or interrupted search returns a restricted legal fallback.
- `setoption name Root Trace value true` exposes per-root-move score, bound, effective depth, nodes and probes of each completed final root-search attempt. `upper` is not an exact score; `screened` is a reduced-depth estimate. Classic aspiration failures are re-searched as before; the reported coverage is the final complete attempt, while the total nodes include earlier attempts and incomplete later work. Trace is disabled for timed matches. Classic tracing does not switch root policies.
- `Root Policy`: **classic** (default, same v5 path), **ranked** (iterative root ranking with full-depth PVS), **review** (score-margin probes for previously weak late quiets, verify any plausible challenger at full depth), **challenge** (review plus explicit wide-window verification of one or two independently chosen prior near-leader alternatives; a static child-eval tie-break is charged to the same total search budget). All variants are selectable with UCI; none reduces the opponent's playing strength.

## Paired matches

Each row comprises eight opening pairs with colors reversed, one worker and 16 MiB hash each, fixed identical milliseconds per move, same CPU affinity within each pair, no book/tablebase/time/score adjudication, actual legal board results only. Opponent is unweakened official Stockfish 19, SHA-verified release, Skill Level 20, UCI_LimitStrength false. All moves and measured per-move times/depths, opening families, selected options and binary SHA-256 are archived. Unfinished games at the 300-ply cap are not scored as draws.

| Policy | Opponent | ms | W | D | L | Unfinished | Openings | PGN |
|---|---|---:|---:|---:|---:|---:|---|---|
| ranked  | Meepo v5 | 50 | 2 | 4 | 10 | 0 | openings-holdout.txt | [v7-ranked-v5](matches-v7/v7-ranked-v5.pgn) |
| ranked  | Stockfish 19 | 50 | 0 | 0 | 16 | 0 | openings-neural.txt | [v7-ranked-sf](matches-v7/v7-ranked-sf.pgn) |
| review  | Meepo v5 | 50 | 7 | 4 | 5 | 0 | openings-holdout.txt | [v7-review-v5](matches-v7/v7-review-v5.pgn) |
| review  | Stockfish 19 | 50 | 0 | 3 | 13 | 0 | openings-neural.txt | [v7-review-sf](matches-v7/v7-review-sf.pgn) |
| review  | Meepo v5 | 100 | 3 | 11 | 2 | 0 | openings-confirmation.txt | [v7-review-confirm-v5](matches-v7/v7-review-confirm-v5.pgn) |
| review  | Stockfish 19 | 100 | 0 | 2 | 14 | 0 | openings-confirmation.txt | [v7-review-confirm-sf](matches-v7/v7-review-confirm-sf.pgn) |
| challenge  | Meepo v5 | 50 | 2 | 5 | 8 | 1 | openings-holdout.txt | [v7-challenge-v5](matches-v7/v7-challenge-v5.pgn) |
| challenge  | Stockfish 19 | 50 | 0 | 3 | 13 | 0 | openings-neural.txt | [v7-challenge-sf](matches-v7/v7-challenge-sf.pgn) |
| review (final binary) | Meepo v5 | 50 | 7 | 7 | 2 | 0 | openings-smoke.txt | [v7-final-review-v5](matches-v7/v7-final-review-v5.pgn) |
| review (final binary) | Stockfish 19 | 50 | 0 | 1 | 15 | 0 | openings-smoke.txt | [v7-final-review-sf](matches-v7/v7-final-review-sf.pgn) |

Review is the most promising relative to v5: 7W/4D/5L, then 3W/11D/2L and the exact final binary 7W/7D/2L (different short clocks and opening sets, not a single homogeneous statistical estimate). Against SF19 it recorded 0W/3D/13L, 0W/2D/14L, and 0W/1D/15L. **Zero Stockfish wins in every review run.** Ranked and challenge performed worse against v5. This is not a reason to change the default. The final tested binary has all options; earlier experiment binaries are separately identified in the [index](matches-v7/index.json), and their policies remain available. The complete earlier v5 benchmark, 1W/3D/44L, is a separate mixed-condition result, not replaced or inflated.

## Root coverage diagnosis

Actual loss position, move 32, Black to move:

`r5k1/1p3p1p/6p1/p2p4/P1nP2P1/1PP2Pnq/2Q3N1/2B1R1K1 b - - 0 32`

Stockfish 19 chooses Nd6 at 100k nodes. Meepo classic at 20k/100k still chooses f5; with 500k it chooses Nd6 at completed depth 14. At the same 500k total budget, the new unrestricted policies all still choose f5. Restricting three specific candidates for MultiPV (Nd6/f5/Nb6, an analysis diagnostic only, not a playing-engine advantage) reveals Nd6 as best. From the final completed iteration:

| Policy / 500k total | Completed depth | Best | Nd6 value and nodes | f5 value and nodes | Nb6 value and nodes |
|---|---:|---|---|---|---|
| Classic | 14 | Nd6 | -139 exact / 101,584 | -139 upper / 13,381 | -162 screened / 1 |
| Ranked | 13 | f5 | -80 upper / 6,024 | -80 exact / 71,920 | -80 upper / 8,242 |
| Review | 12 | f5 | -152 upper / 4,848 | -152 exact / 23,755 | -152 upper / 19,935 |
| Challenge | 12 | f5 | -157 upper / 12,488 | -157 exact / 44,280 | -157 upper / 3,973 |
| Restricted MultiPV = 3 | 13 | Nd6 | -114 exact / 31,845 | -241 exact / 38,977 | -158 exact / 108,392 |

The ordinary narrow-window score can equal the leader's alpha, making distinct unverified alternatives appear tied. Giving them wide windows resolves some uncertainty, but additional work also costs search depth; these tests demonstrate that the exact trade-off is not yet good. Do not claim the special filtered result as an unrestricted strength win. Raw coverage of seven selected earlier loss positions (with all four policies and both 20k/100k total budgets, plus the Italian 500k comparisons) is included in `matches-v7/root-coverage.json.gz`. This is a diagnostic development set, not blind evidence or proof of the optimal move. The earlier source review and additional v6 experiments are on the separate research branch.

## Verification

- Default fixed-depth 8 benchmark against the exact v5 binary matched all four scores, legal PVs and node counts, 63,894 total nodes. Wall times on shared hardware are noisy; no speed claim.
- Default rules: 64 independent random perft positions and 334,046 leaf nodes; starting perft depth 5 = 4,865,609; independent mate-in-two 12/12.
- Rust default/all features/no-default-features tests; strict clippy (all-targets/all-features and default); six end-to-end protocol tests, including filtered MultiPV ordering, legal move coverage, independent classic trace equality, bound semantics in trace driver, node budget, asynchronous stop and fallback.
- python-chess analysis at 5,000 total nodes, three selected start moves, MultiPV 3 returned three distinct legal lines at depth 6 (d4/e4/Nf3).
- Each complete PGN was independently replayed to match moves, outcome and rule-based termination; the one challenge-vs-v5 unfinished game is explicitly `*`, not counted in W/D/L.

## Reproduce

```sh
cargo build --release --locked
cargo test --locked
cargo test --locked --all-features
cargo test --locked --no-default-features
cargo clippy --locked --all-targets --all-features -- -D warnings
python -m pip install python-chess==1.999
python tools/verify_root_coverage.py ./target/release/meepo coverage.json
python tools/benchmark_pairs.py ./target/release/meepo ./stockfish19 tools/openings-smoke.txt review-sf.json --candidate-root-policy review --ms 50
python tools/export_matches.py review-sf.json review-sf.pgn "Meepo research review" "Stockfish 19"
```

For independent parallel games, pass `--cpus 0,1,2` on Linux to pin opponents of a pair to one CPU. For other policies, change only `--candidate-root-policy` to ranked/challenge/classic; the referee refuses option overrides that could handicap Stockfish or alter resource budgets. MultiPV and Root Trace are for analysis and not used in strength matches.

**Next scientific gate:** improve neural representation and training corpus independently, and test a much wider range of tactics/quiet positional errors with per-root regret measurements and many paired games. The root coverage tool makes it possible to separate approximate bounds, node allocation, and position scoring. The code does not contain Stockfish, Reckless, Triumviratus, Pawnocchio or Gaia search implementation or weights; the existing MIT-licensed Akimbo evaluation weights are unchanged.
