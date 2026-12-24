# Strength research iteration 3: search and supervised evaluation

## Goal and result

The target is **90% outright wins** against unhandicapped Stockfish 19 at equal compute/time and swapped colors. A draw is not a win. **This target is not met.** These short matches are smoke tests, not an Elo certification or a claim of superiority over Stockfish.

### Reference verification

- Baseline Meepo: published [ad33ac7](https://github.com/spyworldxp/meepo-chess-engine/commit/ad33ac71ff18fcdab9b0b3ce8d08559c681ecd50), release executable SHA-256 `757cf429f3715c72110974717d72a022e3d8b67d07a6ec2738cd5d9a65acd49b`.
- Candidate default: original Rust classical evaluation with guarded search described below; measured executable SHA-256 `8262cc17939aef9e0b00156cec76faf75e921b93be317c9386ffd57071cd5289`.
- Reference: official [Stockfish 19 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19), Linux x86-64 universal archive SHA-256 `9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f`, extracted executable SHA-256 `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`. Archive digest verified against GitHub release metadata. UCI identified Stockfish 19, Skill Level 20 and UCI_LimitStrength=false.
- x86-64 AMD EPYC cloud CPU, Rust 1.88.0, release builds. One worker, same Hash option 16 MiB and equal per-move budget; Move Overhead 0. Timed comparisons pinned each match to a logical CPU on a shared host. These are short-budget tests, not tournament/classical time controls.
- No Stockfish code, executable, neural parameters, opening book or dataset is vendored. The independently generated feature coefficients use only legal positions and UCI evaluation labels.

## Retained search improvements

1. Divide the *existing* Hash memory budget between history-aware transposition-score storage and a small direct-mapped static-evaluation cache. Full key verification avoids cache collision errors. Cache stores only deterministic static evaluation, not history-dependent draw values; normal TT scores still check legal reversible-history context.
2. Guarded reverse-futility cutoffs at shallow non-PV nodes only. Check, mate windows, material-sparse positions, near-rule-50 positions and root are excluded.
3. Guarded late quiet futility at depth 1, after at least one candidate. Check evasions, checking moves, captures, promotions and wide-window PV nodes remain searched.
4. Conservative delta pruning of captures in non-check quiescence, only when sufficient material remains and the capture cannot raise alpha under a 250 cp margin. Checking captures and promotions remain searched.

These are search heuristics, not a proof of minimax equivalence. Keep correctness/tactical gates and matched games in the acceptance process.

## Fixed-depth and tactical verification

| Depth | Baseline nodes | New default nodes | Reduction |
|---|---:|---:|---:|
| 6 | 488,673 | 135,512 | 72.3% |
| 7 | 1,603,883 | 444,027 | 72.3% |

The four benchmark evaluations match baseline at both depths. Five interleaved depth-6 measurements pinned to one logical CPU:

- Baseline: 494, 446, 493, 507, 596 ms; median **494 ms**.
- New default: 188, 221, 160, 183, 183 ms; median **183 ms**.
- Median elapsed time reduced **63.0%** (2.70× throughput on this small fixed-depth workload). Not an Elo measurement.

Both pass the independently generated 12/12 mate-in-two oracle (six KQK and six KRK, 12,000 nodes, seed 93727). Same bare-king conversion against the same baseline defender at 4,000 nodes/move (seed 2401, six positions/class): KQK 6/6, KRK 5/6, KBBK 3/6, KBNK 0/6, total **14/24** for both. All 19 Rust tests pass in default and optional fitted builds. Opening depth-5 perft 4,865,609; Kiwipete depth-4 perft 4,085,603; independent 64-position perft matches 334,046 leaves.

## Paired match results

Eight opening seeds per suite; each played twice with colors swapped. No games left unfinished. The teacher-generation set and the two comparison sets are separately listed under tools. The confirmation set was held apart from both model training and candidate selection.

| Candidate | Opponent | Suite and budget | Wins | Draws | Losses | Win rate |
|---|---|---|---:|---:|---:|---:|
| Published baseline | Stockfish 19 | smoke, 25 ms | 0 | 1 | 15 | 0% |
| Published baseline | Stockfish 19 | holdout, 25 ms | 0 | 2 | 14 | 0% |
| New default | Stockfish 19 | holdout, 25 ms | 0 | 1 | 15 | 0% |
| New default | Published baseline | holdout, 25 ms | 7 | 6 | 3 | 43.75% |
| New default | Published baseline | holdout, 16,000 nodes | 9 | 4 | 3 | 56.25% |

The new search is faster and favors the candidate against the prior Meepo; it does not establish a meaningful change in win rate against Stockfish 19. In the 25 ms holdout comparison, Stockfish's median reported depth was 13 versus Meepo's 5 (selective depth is not identical across engines). The gap is substantial.

Confirmation on a second, independent opening suite at 50 ms/move:

| Candidate | Opponent | Wins | Draws | Losses | Win rate |
|---|---|---:|---:|---:|---:|
| New default | Published baseline | 6 | 6 | 4 | 37.5% |
| New default | Stockfish 19 | 0 | 1 | 15 | 0% |

Stockfish 19 reported median depth 14, Meepo 6, at median wall-response times 51.49 and 51.03 ms respectively. The candidate has **zero outright wins in 32 games** against Stockfish 19 across the two held-apart suites, so 90% is demonstrably unmet in these tests. The new default won 22, drew 16, and lost 10 across its three comparisons to the published Meepo (different budgets, so not a single homogeneous match). Detailed paired result records and executable hashes are in [results-iteration-3.json](results-iteration-3.json).

## Independent evaluation-learning experiment (not a default neural engine)

A reproducible pipeline now:

- Generates novel, seeded legal games by UCI teacher self-play from the eight smoke openings with randomized legal deviations.
- Labels quiet positions from independent shallow search, excludes check, overt tactical moves and forced-mate/large extreme labels.
- Globally deduplicates board/castle/EP states and splits by **whole game**, not random rows (no identical position shared across split).
- Exposes a shared sparse Rust feature extractor (material, mirrored relative piece-square tables, passed/isolated/doubled/connected/blocked pawns, safe mobility, outposts, threats, king shelter and king-ring attacks).
- Learns 486 integer tapered coefficients (243 per phase), via ridge fit around original priors and iterative robust error weighting. Choose regularization/blend using a separate validation subset of training games; outer holdout is only reported.

Data: seed 2407, 256 games, maximum 90 plies, 1,200 teacher nodes per label. 10,686 unique positions, 8,595 training and 2,091 holdout; JSONL dataset SHA-256 `566f03900c16709c8400a571a77f17b511bef48ffdea1fc0b5c091d317e141b9`. Dataset can be regenerated locally, and is not bundled. Teacher was the verified Stockfish 19 executable. The fitter selected lambda 64, blend 0.75. Outer holdout:

| Model | MAE (cp) | RMSE (cp) | Sign agreement |
|---|---:|---:|---:|
| Classical baseline | 152.79 | 205.42 | 87.76% |
| Unfitted feature priors | 150.97 | 202.85 | 87.23% |
| Independently fitted | 145.95 | 194.37 | 89.72% |

This modest teacher-label improvement did not establish playing-strength improvement. Fitted evaluator alone scored 4W/5D/7L vs published baseline at equal 25 ms. Fitted evaluator plus new search scored 7W/5D/4L vs published baseline at 25 ms, and 0W/1D/15L vs SF19 on the holdout. A more aggressive search variant also scored only 5W/4D/7L vs published baseline at 25 ms despite substantially lower depth-7 node count. None of those experimental defaults is promoted. Fitted evaluation is **opt-in** with `cargo build --release --locked --features fitted`; training infrastructure and candidate coefficients are included for repeatable research, not advertised as a trained NNUE or a proven stronger evaluator.

## Reproduce

Use separated executables built from the referenced commits. The default remains a Rust executable with no runtime ML or Python dependency; Python is only for optional training/refereeing.

```sh
cargo test --locked
cargo test --locked --features fitted
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo build --release --locked
python -m pip install python-chess==1.999 numpy==2.3.5
python tools/verify_reference.py ./candidate --reference ./stockfish19 --positions 64 --movetime-ms 25 --openings tools/openings-holdout.txt --report match.json
python tools/verify_reference.py ./candidate --reference ./baseline --positions 0 --nodes 16000 --openings tools/openings-holdout.txt --report nodes.json
python tools/verify_tactics.py ./candidate --count 6 --nodes 12000
python tools/verify_endgames.py ./candidate ./baseline --count 6 --nodes 4000 --seed 2401
python tools/generate_training.py ./stockfish19 labels.jsonl --games 256 --nodes 1200 --max-plies 90 --seed 2407 --workers 4
OPENBLAS_NUM_THREADS=2 python tools/fit_evaluation.py ./candidate labels.jsonl generated-weights.rs --report fit.json
```

The output paths must be fresh. To test new fitted coefficients, compare them to the committed weights, replace `src/weights.rs` only intentionally, build with `--features fitted`, and verify before promoting. The training and match tools never download a network or use an external inference API.

## Research plan for the requested target

A 90% outright win rate vs the world's strongest current engine at equal resources is a research-scale goal, not an achievable promise from this smoke-test budget. The immediate milestones should be reliable whole-game improvement over the previous Meepo, then stronger reference engines at the same time control, then increasing samples against full Stockfish. Workstreams:

- Build an independently trained sparse king-conditioned NNUE with incremental accumulators, integer parity tests, balanced high-quality self-play and deeper labels (millions of positions initially, then much larger if validation justifies it; training data generation dominates compute). Do not copy teacher network files.
- Establish fast exact/reference features and evaluation cache metrics; try more selective move generation, exchange safety, history and reductions only with regression gates.
- Use balanced held-out opening suites, thousands of color-paired games at predeclared time controls, sequential statistical tests and confidence intervals. Track outright win rate separately from score. Compare at the same thread/hash resources.
- Only after single-core strength progresses, implement and validate multi-worker search with fair fixed wall time. A favorable small sample or faster perft is not a win-rate result.
