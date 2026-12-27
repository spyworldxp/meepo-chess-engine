# V20: 200 Stockfish training games, six held-out draws, no wins

**Result:** V20 recorded **0 wins / 6 draws / 26 losses** against official Stockfish 19. On exactly the same held-out opening/color combinations, stable Meepo recorded **0 / 3 / 29**. The fitted correction improved held-out teacher accuracy and drew three additional games, but not a single win. The evidence does not establish a playing-strength gain, and the target of **90% outright wins** is unmet. Stable `main` was not changed.

| Stage | Meepo build | SF19 games | Meepo wins | Draws | Losses | Score with ½ draws | Outright wins |
|---|---|---:|---:|---:|---:|---:|---:|
| Training-game generation | Frozen stable | **200** | 0 | 17 | 183 | 4.25% | 0% |
| External control | Frozen stable | 32 | 0 | 3 | 29 | 4.69% | 0% |
| External, post-training | V20 | 32 | 0 | 6 | 26 | 9.38% | 0% |

**200 training games, not 264.** The additional 64 were validation of playing strength, not learning data. Every game was Meepo against Stockfish; there were no self-play or Meepo-vs-Meepo games. All 264 reached a legally replayable result. Download the [plain 200-game PGN](training-games.pgn), [candidate PGN archive](candidate-pgn.gz), or [stable control PGN archive](stable-pgn.gz). Raw per-move timing/depth/node telemetry: [training](train-telemetry.json.gz), [candidate](candidate-telemetry.json.gz), [control](stable-telemetry.json.gz).

## What changed

V20 freezes the existing MIT-licensed Akimbo evaluation and search; it adds an **opt-in, trained, bounded correction**, not a replacement neural network. Twenty integer features encode phase-dependent calibration, material, central development, pawn attacks/structure and king safety. The correction is clipped to ±32 centipawns at inference, never overrides exact conversion-endgame handling, and requires no GPU during play. On the research branch, build the candidate with `cargo build --release --locked --features v20-residual`. Without that flag the normal evaluator remains active. [Frozen model](../../src/residual_model.rs) · [exact method](../../src/residual.rs).

## How the data were collected

Original chess move sequences, generated locally under a fixed seed. Stockfish screened the 116 final ten-ply book positions to be within ±65cp at 12k nodes. This does not prove theoretical balance. 100 unique openings supplied the training games, played once with Meepo White and once with Meepo Black. Each of the 200 games was completed without resignation, arbitrary max-ply draws or score adjudication: 183 checkmates, 16 legal threefold claims and 1 insufficient-material draw. A further 16 unused opening positions supplied both external 32-game panels.

The 200 games supplied 19,978 nonbook plies. From each game we sampled positions across both sides to move and the early/middle/late thirds of the trajectory. A separate full-strength teacher searched each selected position at 32,000 requested nodes, recording its move, principal variation, evaluation and W/D/L estimates. Added 192 quiet-move diagnostics with an independently forced actual move and separately evaluated actual/teacher alternative children, comparing moves rather than applying each game's mostly losing result to every position. W/D/L estimates were saved but were **not** the model's training target. 93,088,069 actual teacher nodes were recorded in total.

2,784 candidate rows yielded **2,765 unique positions** after 19 same-split duplicates were removed. The final dataset contains 2,382 trajectory roots plus 383 distinct alternative/played children. Openings and both colors were assigned together: training 160 games / 2,213 positions, validation 20 / 275, internal test 20 / 277. Canonical FENs (ignoring clocks) and color-rank reflections have zero overlap across those sets. No held-out external opening root or either panel's postbook position occurred in the fitted training-label set. See [labels](labels.jsonl.gz), [per-game provenance and data filters](labels-summary.json), and [independent FEN and teacher-PV audit](labels-audit.json).

## Actual GPU training

Local NVIDIA RTX 5080, PyTorch 2.12.0+cu130, deterministic full-batch Adam, four regularization settings × 600 steps. Optimize a Huber loss on side-to-move teacher-minus-stable residuals, learning on train only. Select quantized weights by validation MAE, not game performance and not test accuracy. Selected regularization 0.001; final selected train objective 561.40 (regularized Huber units; not a win rate). Static comparisons exclude exact conversion endings and |teacher score| > 1,000cp, including all mates:

| Split | Eligible positions | Stable mean absolute error | V20 mean absolute error |
|---|---:|---:|---:|
| Train | 1,938 | 191.68cp | 182.99cp |
| Validation | 246 | 178.64cp | 172.37cp |
| Internal test | 243 | 213.71cp | **205.47cp** |

Internal test static error improved by 8.24cp (3.86%). It is the error against finite teacher search, not exact chess truth or Elo. Independent Python fixed-point arithmetic agreed with the deployed Rust candidate on all 2,765 positions: 2,687 received a nonzero correction, 1,368 reached the 32cp cap, and 9 exact conversion evaluations were unchanged. [Fit metrics](fit-metrics.json) · [deployment verification](deployment-verify.json).

## What the matches establish

All games ran locally on an Intel Core Ultra 7 265K, 1 thread/player, hash 16 MiB, 16k nodes/player/move, no tablebases, unrestricted Stockfish 19 Skill 20/UCI_LimitStrength=false. Equal-node controls do not mean equal time or unlimited strength, nor does this measure tournament Elo. Training used up to four low-priority CPU lanes. External panels each used two lanes concurrently after candidate source was frozen at `5e1358f`. No paid compute. Independent [PGN, legal outcome and per-move telemetry audit](pgn-audit.json).

The held-out candidate improved the result of six exact opening/color combinations (loss→draw), worsened three (draw→loss) and matched 23. Across the 16 color pairs, six favored V20, three favored stable and seven tied. Score improved by 4.69 percentage points, but an illustrative bootstrap resampling whole openings spans **−4.69 to +14.06 percentage points** (2.5th/97.5th percentiles). This small panel cannot establish a reliable strength gain. Median reported completed depth for V20 was 7 vs 14 for SF19 (stable 8 vs 14 on its own games). Node counters and depths are engine-specific; the comparison motivates work on search and move quality, not a claim about the cause of each loss. [Matched comparisons and overlap checks](paired-comparison.json).

**Decision:** publish the experiment, not a promoted release. The next useful test is to diagnose early quiet defensive mistakes on independent lost positions and measure moves at equal nodes **and** equal time before widening the evaluator. A fresh predeclared Stockfish opening panel is needed for testing any new change; do not tune to these 32 games and reuse them as independent evidence.

## Verification and reproduction

- 21 normal-build tests, 24 opt-in trained-build tests; standard starting-position perft at depth 5 = 4,865,609, Kiwipete at depth 4 = 4,085,603. A four-root depth-7 smoke check gave the same decisions, scores and total 36,704 nodes for historical stable, normal branch build, and pretraining zero extractor. `cargo fmt --check` passed. The final nonzero candidate is intentionally not claimed to have identical search decisions.
- Stable source `1113e0da0fbafdc4d8f8b32caa4376baccf7aa81`; zero extractor/fitter `bbd7a3165fd63595f18b1a66c6c08b0c2e683364`; fitted source `5e1358f`. Official SF19 executable SHA256 `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`; candidate executable `615761c1391a3485bfe9d78842a682726518a966710d18e9a1f8240bac4e0e53`. Model/PGN/data hashes are in the linked audits. No Stockfish weights or executables are bundled.
- [Frozen experimental protocol](protocol.md), [full opening book](openings.json), [build/label/fit/match commands](reproduce.md) and summaries for [training](train-summary.json), [control](stable-summary.json) and [fitted external panel](candidate-summary.json).
