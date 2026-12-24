# Meepo v8: learning which move to prefer

## Scope and result

This is an independent research branch based on Meepo 0.2.0’s original search and existing MIT Akimbo network. The opt-in adapters change output weights, not the opponent, game rules or time allocation. The default remains Meepo 0.2.0. No claim of winning 90% against full-strength Stockfish.

## Candidate-move data and objective

The pilot labeled 350 original positions. Its random openings often created lopsided games. A second generation used plausible MultiPV opening moves and yielded 860 new positions; each move was judged in its own cold 20,000-node Stockfish 19 search. Candidate nominations came from the top three teacher moves at 18,000 nodes plus frozen Meepo’s move. Meepo searched each candidate for 2,500 nodes. The training set uses its own PV endpoint as a differentiable approximation to minimax, not the teacher neural weights.

The merged dataset has 1174 unique roots: 955 train, 131 validation, and 88 fresh test positions, split by whole game. Pilot test cases were excluded after inspection. All 2,762 fresh PV paths were independently replayed from legal root moves to reproduce the recorded leaf FEN. Earlier static-training positions were excluded by the first four FEN fields. Fixed-node teacher labels are approximations, not proof of best play.

The pairwise objective prefers moves with higher teacher score within the same position. Comparisons closer than 12 teacher cp are omitted from pairwise loss; full candidate sets remain in top-choice/regret metrics. Two predeclared export modes: whole output-weight units in the original SIMD kernel, and quarter units in a new wider square-and-dot kernel with independent scalar and exact binary parity checks. Both use 2,048 existing hidden outputs; no extra hidden layer. Unequal opening sets or budgets are not pooled to estimate general strength.

## Held-out positional diagnostics

| Variant | Nonzero / 2048 weight changes | Dataset | Best-choice agreement, base → adapted | Mean teacher regret, base → adapted | Pair cross entropy, base → adapted |
|---|---:|---|---|---|---|
| rank | 1 | validation (131 roots) | 60.3% → 60.3% | 19.97 → 19.97 cp | 0.50510 → 0.50507 |
| rank | 1 | test (88 roots) | 53.4% → 53.4% | 26.83 → 26.60 cp | 0.69342 → 0.69301 |
| rankq | 91 | validation (131 roots) | 60.3% → 60.3% | 19.97 → 19.69 cp | 0.50510 → 0.50464 |
| rankq | 91 | test (88 roots) | 53.4% → 55.7% | 26.83 → 26.35 cp | 0.69342 → 0.69379 |

These are fixed-tree, shortlisted-move estimates. The model changes the actual search tree, so game outcomes below are the decisive test.

## Complete head-to-head tests

All rows use paired, reversed colors, one thread and 16 MiB hash. Full-strength Stockfish 19 uses skill 20, strength limit disabled. Both players of a pair use the same CPU and time or node budget. Every record is replayed legally without score adjudication. Claimable draws are allowed; any position still ongoing at 300 plies is labeled incomplete, not a draw. A 100-ms Stockfish test is run for both models; a positive 50-ms base-engine screen additionally triggers a held-out 100-ms confirmation against base. Equal-node games are an auxiliary, not a substitute for equal-clock strength.

| Candidate / opponent | Budget | Opening set | W | D | L | Incomplete |
|---|---|---|---:|---:|---:|---:|
| rank-sf19-100 | 100 ms/move | openings-confirmation.txt | 0 | 0 | 16 | 0 |
| rank-sf19-50 | 50 ms/move | openings-neural.txt | 1 | 2 | 13 | 0 |
| rank-v5-100 | 100 ms/move | openings-confirmation.txt | 4 | 7 | 5 | 0 |
| rank-v5-50 | 50 ms/move | openings-holdout.txt | 4 | 11 | 1 | 0 |
| rank-v5-8000 | 8,000 nodes/move | openings-holdout.txt | 4 | 9 | 3 | 0 |
| rankq-sf19-100 | 100 ms/move | openings-confirmation.txt | 0 | 3 | 13 | 0 |
| rankq-sf19-50 | 50 ms/move | openings-neural.txt | 1 | 3 | 12 | 0 |
| rankq-v5-100 | 100 ms/move | openings-confirmation.txt | 4 | 6 | 6 | 0 |
| rankq-v5-50 | 50 ms/move | openings-holdout.txt | 6 | 6 | 4 | 0 |
| rankq-v5-8000 | 8,000 nodes/move | openings-holdout.txt | 4 | 9 | 2 | 1 |

## Decision

Across distinct SF19 screens this run observed 2 wins, 8 draws and 54 losses. The whole-step candidate checkmated as White with [42.Qh7# in the Slav](verified-slav-win.pgn); the fractional candidate checkmated as Black with [61...Rg2# in the French](verified-french-win.pgn). Both wins were in 50-ms screening and neither variant won in the separate 100-ms SF19 confirmation. These are honest board wins, not a general strength claim or the requested 90% outright-win rate. Neither changes the default. Include wider opening diversity and much larger validation sets before promotion.

[Generated pilot, balanced and combined paired-move datasets](generated-data.zip). Tests with quarter-unit or native-unit weights each passed 256/256 independent Python/Rust score checks. The frozen fractional checkpoint was reproduced byte for byte before any games were evaluated.

[Machine-readable match manifest](manifest.json) · [PGNs, telemetry, training/validation metrics and parity cases](evidence.zip)

## Reproduce

```sh
cargo build --release --features ranking-head
cargo build --release --features ranking-q4
# Without either option, default Meepo is unchanged.
```

Training: generate_ranking.py, merge_ranking.py and train_ranking.py under tools/. The accompanying research checkpoint contains the original generated game data, model bytes and scripts. To reproduce score gradients or parity, build the frozen Meepo with head-export. All network inference remains Rust CPU code. Reference engines are only separate benchmark/teacher processes; no external code or network data was copied from Stockfish.
