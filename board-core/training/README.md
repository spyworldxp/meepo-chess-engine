# Stage 5 original Meepo evaluator

`../networks/meepo-s5.nnue` is an original experimental Meepo network fitted from random initialization (seed 2305001). The trainer and integer inference reference were written for this model. No published Stockfish network, Meepo checkpoint, engine source fragment, tablebase or pretrained tensor was loaded. Stockfish evaluations are training targets, not initializer weights. Real RTX 5080 CUDA optimization was used. No network fetch was needed in the recorded run.

**Frozen weights:** 196,812 bytes, SHA256 `9087f0b30a86303e71488117f5a4948a30fcae19fa0a2e5138fa559aa407b8fd`. A temporary all-zero compile fixture was replaced before measurement; it is not the shipped model.

## Data, splits, limitations

- **Public:** Cached [Lichess CC0 evaluation export](https://database.lichess.org/#evals) from Meepo V17 (`0e987c2fe70bc6e9571ed3f488c9784df96ff305`, `docs/v17-research`). V17 accepted 1,000,000 depth ≥20 static evaluations, from mixed Stockfish versions, with CP relative to White converted to CP relative to the mover. In this experiment every fourth row (index 0,4,8,… reset within each of 245 shards) is considered. Every complete raw shard SHA256 is verified against its manifest. 250,000 sampled; 211 duplicate/reserved, 249,789 retained. These inputs go **only** to training. Public archive positions have no true game/opening IDs; independence of public source games cannot be proved. These are sampled positions, not 249,789 played games.
- **Local:** Meepo V20 `ed8c97fc65d79694b9814e97da5c620ccfb6ecc2`, `docs/v20-training`. Original local game positions and alternative-child positions were labeled independently by official Stockfish 19, 32,000 requested nodes. Only position-level mover CP is used. Forced-move scores and game results are not numeric targets. Mate labels excluded. The cached 200 PGNs are checked against each labeling record's PGN digest. The V20 game/opening partition is preserved: opening pairs 0–79 / 80–89 / 90–99, 160/20/20 games. Both colors of each opening stay in the same split. No PGNs or raw large inputs checked in here.
- **Leakage:** For membership, normalize the mover to white via rank and color flip if needed, then take the lesser of the placement and its horizontal reflection. Ignore all castling rights, en-passant fields and clocks for membership: a position with changed rights, EP target or clocks is still reserved if its piece/mover context matches. This is a *stricter exclusion*, not legal game augmentation; no horizontal mirroring is applied to features, and no mirrored castling move is inferred. Reserve every actual position in all validation/test PGNs, plus teacher-labeled children. Reserve all 100 fresh Stage 5 arena endpoints **and every legal prefix** and the two Stage 4 fixture root lists before admitting any training example. Test has first priority for duplicate labels, validation second. The two labeled held-outs have zero shared normalized keys, and training has none in either held-out trajectory or panel. Full manifest, drops and split-key digests: `dataset.json`.
- **Final rows:** 251,798 distinct training inputs (249,789 public + 2,009 local), 259 validation, 256 test. Local training rows are visited four times per epoch including the ordinary visit. Repetition is **not** counted as new data.
- **Not a strength claim.** The 256-label V20 test has model MAE **306.80 cp**, unmodified Stage 4 Rust classical evaluator **275.40**, material-only **286.21**, zero **411.23**. On 259 validation rows: Stage 4 classical **240.80**, network **277.62**. The network was worse than the actual incumbent static evaluator on both sets (`stage4-classical.json`). Material-only uses fixed 100/320/330/500/900 values. Proxy probability MAE (tanh(cp/400)/2) is 0.18274 vs material 0.18262. Raw CP is not clipped in these numbers; full metrics including ±1000 clipped errors are in `metrics.json`. On the 100 fresh balanced opening roots, model MAE 42.66 vs zero 44.96 cp, but RMSE 56.60 vs 51.79. These are static estimates against 8,192-node screen labels, not game results. No architecture choice or checkpoint used that panel's scores.

## Network and binary format

Little endian, no padding; file consists of `MEEPNN01` (8 bytes), 3072×32 signed i16 row-major embedding weights, 32 signed i16 shared biases, 64 signed i16 output coefficients, one signed i32 output bias. For each perspective, orient black via square XOR 56. Relative king bucket: `2*(rank>=4)+(file>=4)`. Feature row: `(bucket*12 + (opponent_piece?6:0) + piece_kind)*64 + relative_square`; piece kind P,N,B,R,Q,K = 0..5, including both kings. Add active rows to shared bias with signed i32 sums; clamp each to [0,127]. Dot against the first 32 coefficients for the mover and last 32 for the opponent, add output bias, divide by 64, **truncate toward zero**. No PSQT, explicit material head, turn constant, clock, castle, EP or draw logic is in the file. Search may combine this with other evaluators separately.

## Fit and verify

Run from `board-core/`. Use a **new** DATA directory. Requires Python 3.12, NumPy 2.5.1, chess 1.11.2, PyTorch 2.12.0+cu130, and CUDA GeForce RTX 5080 for the guarded training program. The independent integer decoder is stdlib only. Reproducing requires the original cached data (V17 raw + manifests; V20 raw/teacher & raw/train); a different public archive snapshot will not reproduce the model. `dataset.json` records the SHA256 of every consumed shard, local label file and panel. These filenames are relative to the supplied data roots. No downloads are performed by these scripts.

```bash
PUBLIC=/path/to/v17/raw
V20=/path/to/v20/raw
DATA=/new/scratch/meepo-stage5-data
PANELS=(validation/stage5/arena/panel.json validation/stage4/paired-sf19/openings.epd validation/stage4/qualified-stage4-sf19/openings.epd)
python -B training/prepare.py --public "$PUBLIC" --v20 "$V20" --panel "${PANELS[@]}" --out "$DATA" --stride 4
cmp "$DATA/dataset.json" training/dataset.json
mkdir "$DATA/replay"
nice -n 15 taskset -c 18,19 python -B training/train.py --data "$DATA" --out "$DATA/replay" --model "$DATA/replay/final.nnue"
cmp "$DATA/replay/final.nnue" networks/meepo-s5.nnue
python -B training/reference.py networks/meepo-s5.nnue --parity "$DATA/parity.tsv" --panel "${PANELS[0]}" --report "$DATA/opening.json"
cmp "$DATA/parity.tsv" training/parity.tsv
cmp "$DATA/opening.json" training/opening-holdout.json
python -B training/audit.py --teacher "$V20/teacher" --artifacts training --model networks/meepo-s5.nnue --panel "${PANELS[@]}"
```

For the exact Stage 4 comparison, add `--stage4-dir /path/to/clean-stage4-checkout --classical-report "$DATA/classical.json"` to the audit command and compare against `training/stage4-classical.json`. It checks the frozen Git revision and directly links the unmodified Stage 4 Rust evaluator in a disposable temporary directory.

If CPU indices 18,19 do not exist locally, pick two allowed CPU cores. Preparation is CPU-only; accelerator training is single-GPU, deterministic FP32, seeded AdamW and no CPU fallback. 16 epochs × 252 batches = 4,032 updates; epochs 4–16 use straight-through quantization for exact integer forward evaluation. Selection by lowest validation proxy MAE (epoch 16); test evaluated only after selecting the export. Every tensor is reconstituted from the seed or randomized initialization, not imported from a pretrained engine. Quantized input scale 32, output coefficient scale 256, output bias scale 64. Data + working model peaked at 458.01 MiB of PyTorch GPU allocation. Software fingerprints, objective and schedule are in the trainer and `metrics.json`. `audit.py` compares all six aggregate numerical metrics independently from raw held-out FENs through the integer weights for both partitions, and verifies the 16 published legal parity examples. Use `reference.py MODEL --fen '...'` for one score.

A second independent training process reproduced all 16 validation records and the 196,812-byte file byte-for-byte on the same hardware/software; see `replay-verification.json`.
