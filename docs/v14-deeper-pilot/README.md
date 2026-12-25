# V14: 96-game deeper-label GPU pilot

**Result:** v14 won the short color-paired match against v13 (10 wins, 11 draws, 3 losses), but did **not** win against full-strength Stockfish 19 (0 wins, 2 draws, 22 losses). The test ranking metric also regressed. Leave the stable engine unchanged. The experiment was [specified before fitting](PROTOCOL.md), commit `de0104341772109102223f4d51045eff19af8444`.

## What changed

- A finite, two-worker, low-priority 96-game run (48 verified shards, no external game corpora) produced 2,030 static CP/WDL labels and 489 move-ranking groups. 88 games reached a rules result and eight capped games kept unknown outcomes. Static sample turns: 1,024 white / 1,006 black. The initial v13 run mostly inherited legacy CP labels without measured WDL or outcomes; the small v14 pilot applies them directly.
- SF19 budgets: 32k normal, 96k deep; 1,382/2,030 static labels received deep budgets (median 96,027 actual nodes). All 1,586 ranked candidate leaves received at least 96,000 actual teacher nodes. Total elapsed for both label workers was about 153 seconds (13.3 static labels + 3.2 ranking groups/s, aggregate). This is local hardware/pilot sampling throughput, not a promise of corpus quality or linear scaling.
- Filtering explicitly checked 87,616 unique historical FEN keys and 2,366 prior game groups, then all 52 blocked opening roots; no prior-position/cross-split/game conflict. One within-pilot duplicate removed. 76/10/10 games split across train/validation/test, respectively: 2,909/374/332 encoded positions. Ranking siblings are not independent games.
- Warm-started only model weights from the independent v13 best checkpoint. Same RTX 5080, BF16/dense, 12,387,842 parameters, three epochs / 114 optimizer steps, LR 0.00015 and batch bound 128. Validation selected epoch 1, 38 steps (loss 1.459590), not the final epoch (1.499857). Test was not consulted during model selection. No external weights.
- Selected integer model SHA256: `06a2a2f3be166c02333e469f591766c303601ea7b15d3c7df90903e945c62bdb`, 22,023,192 bytes. Each model independently matched native Rust on all 374 validation and all 332 test positions, including material/phase. 6 Python tests and 21 Rust tests passed.

| Frozen model on the exact same samples | Static MAE (cp; lower better) | Best-ranked choice | Mean ranking regret (cp; lower better) |
|---|---:|---:|---:|
| v13, 208 validation positions / 49 roots | 179.93 | 38.78% | 45.67 |
| v14, same validation | 182.88 | 38.78% | 44.35 |
| v13, 188 test positions / 45 roots | 233.03 | 28.89% | 35.69 |
| v14, same test | 232.10 | 28.89% | 36.71 |

## Paired matches

Replayed every PGN and checked every terminal result. Twelve frozen balanced openings each with colors reversed, 50 ms/move for both, one thread and 16 MiB hash each, paired opponents pinned to the same core. No adjudication or unfinished games. v13 and v14 ran identical native binary/search, differing only in their evaluation file.

| Reference | Wins | Draws | Losses | Score (points / games) | Outright win rate |
|---|---:|---:|---:|---:|---:|
| Frozen v13 | 10 | 11 | 3 | 15.5/24 (64.6%) | 41.7% |
| Full SF19 | 0 | 2 | 22 | 1/24 (4.2%) | 0% |

v14 scored more than v13 in 7 of 12 opening pairs, tied 3 and lost 2. Both sides' median responses 50.46 ms, depth 10 each. Against SF19, 22 checkmates and two threefold draws; median move responses 50.46 vs 50.19 ms and median depths 10 vs 15. Reported CPU steal 0% throughout on the assigned cores. The v13-v14 score is an encouraging *single short-match result*, not established Elo or a win-rate comparison across different books. The preregistered composite target did not pass because test ranking regret worsened. The 90% outright win goal remains unachieved.

## Reproduce and reuse

The companion `synthetic-pilot-data.zip` includes the generated raw corpus, immutable SHA manifests, exact encoded npz shards and sidecars, and filtering audit. `evidence.zip` contains the verified PGNs, per-move timings, held-out evaluation outputs, exact training report/config and frozen openings. Neither includes teacher weights/executables, private optimizer state, machine credentials or user games. The native model is intentionally opt-in. From this branch:

```sh
cargo build --release --locked --no-default-features --features gpu-backbone
MEEPO_NNUE_MODEL="$PWD/docs/v14-deeper-pilot/best.mgpu" ./target/release/meepo
```

To reproduce the pilot training, extract `synthetic-pilot-data.zip` into a fresh directory and supply the independently trained v13 best PyTorch checkpoint from the private v13 run. The frozen quantized export alone is not an optimizer checkpoint.

```sh
python -m tools.gpu.train <pilot>/dataset <new-run> --config configs/gpu-v14-deeper-pilot.json --device cuda --precision bf16 --warm-start <v13-run>/best.pt
python -m tools.gpu.export <new-run>/best.pt <new-run>/best.mgpu
```

To regenerate source labels, use `tools.gpu.generate` with the archived generation settings, teacher/learner and openings hashes. Apply `tools.gpu.filter_warm_cohort <v13-starter>/dataset <raw-pilot> <filtered> --expected-shards 48`, then `tools.gpu.pack` and `tools.gpu.audit_starter` with the two scale books, v13 novel book and v14 pilot book. Inference requires no GPU, Stockfish or Python. For further investigation, first increase independent data diversity and use larger **fresh** holdout games; the current program has not shown robust strength against Stockfish.
