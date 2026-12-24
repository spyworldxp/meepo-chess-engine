# Independent compact neural evaluation research (iteration 4)

**Status:** working quantized neural evaluator and repeatable training pipeline; **experimental and opt-in only**. In iteration 4 the default was the classical evaluation/search from iteration 3; see the [current report](strength-iteration-5.md) for the later default. The target of 90% outright wins against full-strength Stockfish 19 is not met. The new network is weaker in current whole-game tests, and is not advertised as a strength upgrade.

## Architecture

This is original code, not a port of or a loader for any reference network. Runtime inference is pure Rust and integer-only:

- Two shared, side-relative **32-unit** hidden accumulators. For each perspective, orient ranks toward that side, reflect files toward its king's nearest edge, and select one of four own-king buckets (home/advanced rank × edge/central file). Each occupied square activates an indexed relative-color/piece/square feature. Kings are included.
- Train factorized embeddings: 768 shared rows and 3,072 bucket residual rows; combine them during export into 3,072 × 32 signed i16 weights. A material/phase baseline and separately trained additive tapered skip stabilize a small corpus. The neural residual has clipped squared activations, two phase-weighted output heads and a tempo term.
- Accumulate i16 features with validated worst-case bounds (at model load check max absolute activation sum even across intermediate deltas). Update only before/after move squares, including actual castle destinations, EP victim, promoted piece and capture. Refresh *only* a perspective whose king bucket or mirror transform changes. A hypothetical null pass preserves both accumulators; side-to-move tempo is applied at inference. The full bitboard difference update is available as an independent comparison path.
- Search keeps a per-ply accumulator, reuses it across PVS re-searches, and uses the existing static cache; this does not add an external inference service or runtime training dependencies. Bare-king heuristic conversion remains in front of neural search evaluation, and rules/mate/draw handling remains unchanged.
- The shipped binary is **209,106 bytes**, 104,545 exported parameters. Training neural parameter count 122,977 plus 7,680 separate sparse linear fit dimensions. It is intentionally small; it is not equivalent to modern Stockfish's large, much more thoroughly trained architecture.

### Binary format

Little-endian: eight bytes `MEPONN02`, four i16 header values (4 buckets, 768 base features, 32 hidden units, version 2), 32 bias values, 3,072 × 32 embeddings, 3,072 × 2 additive skip values, 32 MG and 32 EG output weights and one tempo cp. Each field after the magic is i16. Version 1 (`MEPONN01`, format version 1) lacks the additive skip; it is also supported for reproducing the ablation. The compiler embeds the original trained binary. No reference net or code is bundled.

Activation and output scales both 256. For each hidden unit, clamp accumulator to [0,256], square, take White–Black difference and dot into each output head. Interpolate by phase in [0,24], scale to centipawns (one normalized network output unit corresponds to 400 cp), and add integer tapered material/skip and tempo; division truncates toward zero. The Rust parity fixture tests 256 exported scores exactly.

## Data and training

Reference: verified official [Stockfish 19 CPU release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19); same executable as iteration 3, SHA-256 `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`. UCI Skill Level 20 and UCI_LimitStrength false. Teacher binaries, external code and NN weights stayed outside repository. Data consists of locally generated legal positions and UCI numerical evaluation labels only.

- Primary corpus: 1,024 seeded games, seed 8412, 1,600 teacher nodes per move, up to 100 plies, six single-thread workers. **44,280 unique quiet positions** (over four times iteration 3). SHA-256 `c4b0fc12e4ecd09324be7403c1ea1cecb535dace3c2797382e6b1bf630550aef`.
- Whole-game split: 30,026 actual training positions, 5,184 inner-validation positions, 9,070 untouched outer holdout. Globally deduplicate exact board/side/castle/EP identity first. Use inner validation for regularization, neural epoch selection and blend; report outer holdout after selection.
- Separate confirmation corpus: 192 games, seed 1937, 3,000 teacher nodes/move, max 100 plies and different opening seeds. 8,566 unique positions SHA-256 `62e7249932cfc9086a6270cca5ebdb5d51394d1d2c49901320cf73dbfd22164f`. None share exact board state with the primary corpus, verified by the parity/referee tool. This corpus was never used for fitting or blend selection.
- NumPy/SciPy CPU training: sparse shared/bucket feature matrix, regularized robust ridge additive skip (selected lambda 128), Adam with robust Huber-style error clipping, higher regularization on bucket-specific embeddings and early stopping. Train a residual and choose a nonzero blend on inner validation; selected epoch 1 and blend 0.125. This model is mostly a learned additive skip with a small neural residual, not a proven powerful network.
- V1 ablation without the skip selected epoch 2; trained binary SHA-256 `51ceb47ac2e389dec80d0bda5ee690e65789a344050a6eca55e65ea763da177f`. Retained V2 binary SHA-256 `92bf3c412acb2da2f7c4e3db0055c0efbfb74aebe05dd5a41fc1b9da2802785a`. Both are generated locally; no third-party network parameters are used.

### Label accuracy

| Model | Primary holdout MAE (cp) | Primary RMSE | Primary sign agreement | Independent corpus MAE (cp) | Independent RMSE | Independent sign agreement |
|---|---:|---:|---:|---:|---:|---:|
| Classical Meepo | 182.34 | 233.42 | 90.60% | 167.46 | 219.70 | 88.75% |
| V1 quantized neural | 187.62 | 236.16 | 87.05% | 178.38 | 227.35 | 84.66% |
| V2 quantized skip + neural | 181.54 | 229.70 | 89.07% | 174.44 | 220.51 | 85.76% |

The retained V2 model shows only a modest primary-label error improvement and is weaker on the independent corpus. Quantization MAE versus floating inference 0.60 cp, max error 2.51 cp. Rust integer inference agrees with **256/256** Python-exported scores. Label accuracy alone does not determine playing strength.

## Performance and verification

On the same x86-64 AMD EPYC cloud host and Rust 1.88.0 release build, five pinned runs of 50,000 deterministic legal transitions each:

| | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Median |
|---|---:|---:|---:|---:|---:|---:|
| Full neural refresh + score, ns | 1397.8 | 1396.9 | 1405.7 | 1401.0 | 1363.6 | 1397.8 |
| Incremental move delta + score, ns | 426.9 | 429.3 | 433.6 | 430.6 | 444.1 | 430.6 |

Median incremental path **3.25× faster** than rebuilding both neural accumulators, exact score checksum in every run. This is a neural microbenchmark, not a 3.25× whole-engine or Elo improvement. Neural bench depth 7 took 0.367 s (363,941 nodes) in one pinned shared-host measurement vs prior classical 0.501 s (444,027 nodes); evaluation scores differ, and depth 6 was 0.159 s vs 0.154 s. Playing tests are the promotion gate.

Default classical result is unchanged: same four scores, 135,512 depth-6 nodes and 444,027 depth-7 nodes as iteration 3. No new pruning changes are enabled. Five pinned depth-6 times prior/new medians 140/145 ms; three depth-7 medians 520/530 ms, within shared-host run spread (not a measured default speed gain).

Validation: fmt/check/clippy with all features; 19 tests default and fitted-only; 23 tests with NNUE and all features. NNUE tests compare thousands of incremental moves with full refresh, exact color symmetry, castling, EP, promotions and underpromotions, captures and null state plus the 256-position parity fixture. Legal initial depth-5 perft 4,865,609; Kiwipete depth-4 perft 4,085,603; independent 64-position perft 334,046 leaves in default and NNUE builds. Independent mate-in-two oracle 12/12. Neural benchmark and UCI executable tested.

## Whole-game comparisons and decision

A new hand-entered eight-opening suite (`tools/openings-neural.txt`) was withheld from teacher generation and fitting. Both side assignments for each opening, one search worker and 16 MiB Hash, equal per-move time budget, unhandicapped opponent. Each comparison has 16 completed games.

| Candidate | Opponent | Budget | Wins | Draws | Losses |
|---|---|---|---:|---:|---:|
| V1 compact neural | Iteration 3 Meepo | 25 ms | 2 | 1 | 13 |
| V2 skip + neural | Iteration 3 Meepo | 50 ms | 0 | 5 | 11 |
| Iteration 3 classical | Stockfish 19 | 50 ms | 0 | 2 | 14 |
| V2 skip + neural | Stockfish 19 | 50 ms | 0 | 1 | 15 |

At 50 ms median reported depth 6 Meepo vs 14 Stockfish. These samples are short time-budget checks, not tournament Elo estimates. **The trained model loses to current Meepo in paired testing, and won none of its games against full Stockfish 19. Do not enable as the default.** Previous validated iteration-3 gains against older Meepo remain the default. The new architecture is a tested foundation for learning at much larger scale.

## Reproduce and scale

Optional Python requirements: python-chess==1.999, numpy==2.3.5, scipy==1.17.1. The baseline/extractor is a normal Meepo Rust build. Teacher is separately obtained from the official release, never copied into this repository.

```sh
cargo build --release --locked
python tools/generate_training.py ./stockfish19 labels.jsonl --games 1024 --nodes 1600 --max-plies 100 --workers 6 --seed 8412 --manifest labels.json
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python tools/train_nnue.py labels.jsonl original-model.bin --report training.json --parity parity.jsonl --baseline ./target/release/meepo --epochs 20 --seed 8412 --linear-skip
# Deliberately replace src/nnue-model.bin only with a verified locally exported binary.
cargo test --locked --features nnue
cargo build --release --locked --features nnue
python tools/verify_nnue.py ./target/release/meepo --parity parity.jsonl
./target/release/meepo nnue-bench 50000
# Play with the experimental binary:
./target/release/meepo play 5
```

The model-compatibility fixture `tests/nnue-parity.tsv` is FEN/tab/score from the selected binary's export; regenerate it only when intentionally promoting a newly verified model. Default `cargo build --release --locked` does not use the neural model. `nnue` takes priority if built together with the older `fitted` feature.

For scalable data generation, generate disjoint game-ID shards with the same teacher, opening-file digest, seed, budget and max plies. Each command writes a fresh manifest:

```sh
python tools/generate_training.py ./stockfish19 shard0.jsonl --games 1024 --game-offset 0 --nodes 1600 --max-plies 100 --workers 6 --seed 8412 --manifest shard0.json
python tools/generate_training.py ./stockfish19 shard1.jsonl --games 1024 --game-offset 1024 --nodes 1600 --max-plies 100 --workers 6 --seed 8412 --manifest shard1.json
python tools/merge_training.py merged.jsonl --manifest merged.json --shard shard0.jsonl shard0.json --shard shard1.jsonl shard1.json
python tools/generate_training.py ./stockfish19 independent.jsonl --games 192 --nodes 3000 --max-plies 100 --workers 4 --seed 1937 --openings tools/openings-confirmation.txt
python tools/verify_nnue.py ./target/release/meepo --parity parity.jsonl --dataset independent.jsonl --training labels.jsonl --baseline ./classical-meepo
python tools/verify_reference.py ./target/release/meepo --reference ./stockfish19 --positions 64 --movetime-ms 50 --openings tools/openings-neural.txt --report sf19.json
```

The merger validates shard SHA-256, settings, game-ID ranges and split counts, rejects overlapping games and deduplicates with a disk-backed SQLite index. Tested two 4-game shards: 65 valid positions, 44 train/21 holdout; duplicate ranges rejected before output. This is a path toward millions of positions without manually reconstructing labels. The trainer currently loads its selected corpus in RAM; for much larger sets, next implement sharded/minibatch streaming, explicit checkpoint/resume, high-quality balanced deep labels and held-apart games. No large datasets or teacher executables are vendored.

To approach the requested target, increase data quality/scale and capacity only after validation improves, then re-train independently and run larger color-paired matches at several equal time controls. No promise of 90% wins is supported by this research-scale gap.
