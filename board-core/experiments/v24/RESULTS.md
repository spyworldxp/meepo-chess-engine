# V24 five-engine teacher pilot: verified outcomes

Five genuine UCI teachers supplied independent supervision for one original Meepo NNUE. A matched Stockfish-only fine-tune and the unchanged classical Stage 6 binary are controls. The 90% outright target was **not met**. No promotion, no change to stable main, no Elo claim and no requested-node setting described as tournament strength.

## Full Stockfish 19 matches (new, color-paired)

|Meepo evaluation|Wins|Draws|Losses|Outright wins|Score|Legally replayed plies|
|---|---:|---:|---:|---:|---:|---:|
|classical|0|1|199|0.0%|0.25%|11,091|
|sf-only|0|0|200|0.0%|0.00%|11,648|
|ensemble|0|0|200|0.0%|0.00%|11,840|

600 completed games: exactly 200 per variant. **Same 100 independently locked fresh openings, both colors against full Stockfish 19**, one thread and 16 MiB per side, 4,096 requested nodes per move, roomy safety clock. All outcomes replayed from PGN. No time forfeits or illegal moves. These games did not feed either training checkpoint. [Audit, PGNs and actual engine nodes](artifacts/arena).

- classical: {'CHECKMATE': 199, 'THREEFOLD_REPETITION': 1}; median annotated depths Meepo 3.0, Stockfish 12; observed max annotated nodes 4096/4120. Fastchess logged 6 missing-score annotations; moves and outcomes were replayed, missing evaluations were not fabricated.
- sf-only: {'CHECKMATE': 200}; median annotated depths Meepo 3, Stockfish 12.0; observed max annotated nodes 4096/4140. Fastchess logged 1 missing-score annotations; moves and outcomes were replayed, missing evaluations were not fabricated.
- ensemble: {'CHECKMATE': 200}; median annotated depths Meepo 3, Stockfish 12.0; observed max annotated nodes 4096/4139. Fastchess logged 1 missing-score annotations; moves and outcomes were replayed, missing evaluations were not fabricated.

Compare the **same opening and same Meepo color**, not a Meepo-vs-Meepo trial:
- Ensemble versus classical: 0 better game outcomes, 199 equal, 1 worse; net -0.5 points across 200.
- Ensemble versus sf-only: 0 better game outcomes, 200 equal, 0 worse; net +0.0 points across 200.

## What really trained

- 2,465 five-way complete positions: 1,964 train, 250 validation, 251 test. 95 roots without matching exact teacher scores dropped from **both** arms, never filled.
- Teacher outputs: stockfish 2,544; reckless 2,552; pawnocchio 2,560; gaia 2,488; lc0 2,560. All cp relative to the mover, mate signals stored separately. Only 629/2,465 positions had all five teachers vote for the same move.
- Each original student used **372 optimizer updates** on the owner's RTX 5080, 12 epochs, same initial weights and row order; no third-party model weights entered Meepo. Zero overlap found between the new rows or arena roots and 251,798 underlying warm-start training feature positions. The old public games' identities are not recoverable for a stronger cross-corpus opening provenance guarantee.

### Frozen test positions (251; same targets for every model)

|Model|Five-teacher proxy MAE ↓|SF proxy MAE ↓|Actual outcome Brier ↓|Vote move beats 1 alternative ↑|
|---|---:|---:|---:|---:|
|warm-start|0.21877|0.21862|0.13069|70.40%|
|sf-only|0.16262|0.16242|0.09415|71.47%|
|ensemble|0.16279|0.16265|0.09419|70.40%|

Both fine-tunes improve static predictions over the frozen initial network, but the five-teacher model does not beat its Stockfish-only control on these common static metrics. Beating one sampled alternative is **not** top-1 move accuracy. Neither static accuracy nor this point result establishes an Elo improvement.

## Verification and limitations

- All 112 Rust release tests passed for each of: default, Stockfish-only, ensemble. Four Python protocol tests passed. Independent compiled Rust/standalone integer decoder: 858/858 positions per fitted network, plus all 251 actual held-out CUDA-to-integer forward results per arm. Each compiled binary passed all 40 fastchess UCI compliance checks.
- Fresh-arena roots come from reproducible legal random openings screened for approximate balance, not a representative human or tournament book. Small, SF-dominated source data and limited search budgets are important limitations. No wall-clock or SPRT strength trial in this pilot. Policy values are teacher preferences, not tablebase truth; four tree-search teachers are correlated and Leela uses incomparable MCTS visit units.
- Recommended next controlled experiment: on teacher disagreements, spend more search on competing root moves and label their *margin*, then test the single-teacher and ensemble alternatives on the same untouched positions before paying for another match panel. Avoid promoting the current ensemble on a static metric or loss-count difference.

[Reproduce the data, training and matches](README.md) · [Teacher provenance](artifacts/teachers) · [Common test metrics](artifacts/common-test.json) · [Arena audits](artifacts/arena).
