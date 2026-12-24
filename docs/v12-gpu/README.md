# Meepo v12: independent GPU-training research pipeline

**Research, not a default upgrade.** This branch adds a standalone original NNUE training and inference path, separate from the existing v5/v11 evaluators. The small checked-in `smoke-model.bin` proves the plumbing, **not competitive chess strength**. It does not beat Stockfish 19 or meet a 90% win target. No GPU was exposed to the validation machine; CPU PyTorch was actually tested, accelerator paths are implemented but not hardware-qualified.

For a ready-to-train width-512 desktop dataset instead of the small smoke fixture, see the [GPU starter and two-step qualification](STARTER.md).

## Architecture

* 42 original v11 feature maps per normalized perspective (piece placement, pawn interactions and local tactical geometry), 64 squares, eight own-king buckets; 21,504 bucketed input features. Shared geometry is in `src/body_features.rs`.
* Factorized shared and bucket-specific sparse `EmbeddingBag` transformers; train **all** rows, biases and two phase output heads, not an anchor correction. A tapered material score is a fixed skip. Width 32–1,024 (multiple of 16), default production width 512, approximately 12.39 million trainable parameters.
* FP32 sparse accumulation, clipped squared activations, midgame/endgame interpolation, optional device autocast for dense output. CPU FP32, CUDA/HIP BF16 or FP16 as supported, XPU FP32 by default. This is a single-device implementation, not a distributed/multi-GPU claim. GradScaler used for supported FP16 path.
* Export folds factorized rows into original `MGPU0001` int16 format, validates numerical bounds; independent Rust engine uses incremental per-perspective/bucket caches, scalar and AVX2 paths. Model supplied at launch, not an embedded teacher. Default build is unchanged. Existing separately licensed Akimbo MIT asset and attribution remain in the historical repository, but the lean independent engine does **not** compile that asset.
* Supervision: deterministic generated Meepo, teacher and mixed games; deeper adaptive fixed-node CP and actual UCI teacher WDL; ranking from independently searched candidate children and learner PV leaves; actual end result only for terminal chess games. Capped games are unknown, not draws. Game-ID split is 80/10/10; exact root/leaf conflicts and listed benchmark opening endpoints rejected before training. Similar/transposed positions beyond exact FEN equivalence are not ruled out.

## Install & check accelerator

Install Python 3.11+ and Rust 1.82+ with the supported compiler/toolchain for your OS. Create a venv. On Linux or WSL2:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy python-chess zstandard
# CPU smoke only:
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.hip)"
```

On Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy python-chess zstandard
python -c "import sys; print(sys.version)"
```

For accelerated training, install the correct GPU-specific PyTorch wheel using the [official install selector](https://pytorch.org/get-started/locally/) instead of the CPU wheel. NVIDIA uses CUDA; compatible AMD systems use ROCm/HIP (often Linux/WSL2 subject to AMD's official supported matrix); XPU support requires the relevant PyTorch wheel and compatible device. Follow that hardware/OS stack; don't install competing wheels in one venv. Verify:

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.hip, hasattr(torch,'xpu') and torch.xpu.is_available())"
python -m unittest discover -s tools/gpu/tests -v
```

Use `--device auto --precision auto`, or explicitly `--device cuda:0`/ `--device rocm`/ `--device xpu:0`/ `--device cpu --precision fp32`. Requested unavailable devices fail closed. CUDA load, throughput, AMP behavior and accelerator-specific determinism need a real GPU smoke before launching a large job. CUDA embedding-bag backward may be nondeterministic per [official PyTorch documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.embedding_bag.html); production config therefore does not promise bitwise GPU arithmetic even on the same device. See [EmbeddingBag](https://docs.pytorch.org/docs/stable/generated/torch.nn.EmbeddingBag.html) and [AMP](https://docs.pytorch.org/docs/stable/amp.html).

## Reproducible original training data (CPU)

Install a **genuine independently built or official** Stockfish 19 UCI executable separately from Meepo. [Stockfish official source](https://github.com/official-stockfish/Stockfish) is consulted only by executing it as a separate teacher or competitor; this repo does not copy its GPL code or networks into Meepo. Keep teacher binary, learner executable and source book identical during a generation run. Build a baseline Meepo executable and copy it before rebuilding encoder. All examples use relative paths; on Windows use `target\release\meepo.exe` and paths to actual executables. No CPU affinity args needed on Windows.

```sh
cargo build --release --locked
cp target/release/meepo ./meepo-learner
cargo build --release --locked --no-default-features --features gpu-export
cp target/release/meepo ./meepo-encoder
# Linux; use paths to verified teacher and baseline learner.
python -m tools.gpu.generate ./stockfish ./meepo-learner tools/openings-holdout.txt data/raw --shards 0:1024 --workers 8 --games-per-shard 32 --positions-per-game 32 --seed 817291 --game-offset 1000000 --stride 3 --nodes 50000 --deep-nodes 150000 --nomination-nodes 30000 --leaf-nodes 8000 --play-nodes 3000 --ranking-every 4
python -m tools.gpu.pack ./meepo-encoder data/encoded --raw data/raw --books tools/openings-scale-screen.txt tools/openings-scale-confirmation.txt --max-records 4096
```

Use `Copy-Item target/release/meepo.exe ./meepo-learner.exe` and similarly for the encoder in PowerShell; run the same Python commands on one line with `./stockfish.exe ./meepo-learner.exe` or the actual binary paths. Reduce `--workers` to the number of available CPU workers; optional Linux `--cpus` pins each worker.

1024 shards × 32 games × 32 samples = **about 1.05M candidate static samples before exclusions**, plus ranked groups. Games ending early, label cutoffs, leakage filtering and dedup reduce actual count. Increase exclusive shard range using same settings, or generate a distinct new cohort with new output/seed/game offset; pack a new immutable manifest and inspect actual accepted counts. Use odd stride (e.g. 3) to alternate sampled side. Generation is CPU teacher bound; avoid assuming GPU training accelerates positions labeling. Raw manifests include teacher/learner/opening hashes, node settings, game groups and source provenance. Completed shards are skipped only after SHA check. To resume, rerun identical command; you may adjust workers or shard range, but not the immutable parameters. After confirmed worker death, explicit `--break-stale-lock` permits reclaim. Use one packer per output directory; rerun it unchanged after interruption. For expanded data, use a new encoded output directory. Preserve disjoint golden test and validation groups.

### Optional lawful train-only positions

The official [Lichess Open Database](https://database.lichess.org/) publishes CC0 evaluation dumps. This importer performs no download and accepts bounded local JSONL, gzip, zstandard, or decoded stdin. The evaluation-dump page describes FEN, depth, knodes and CP/mate/PV but does not explicitly specify CP perspective; verify your source's convention and explicitly choose `--cp-perspective white` or `stm`. The snapshot name and decoded consumed-prefix digest are recorded. A declared full-dump digest is metadata only, not verified by bounded ingestion; independently verify full file if needed.

```
python -m tools.gpu.import_lichess lichess_db_eval.jsonl.zst data/public --snapshot ACTUAL_EXPORT_DATE --cp-perspective white --limit 1000000 --scan-limit 2000000 --min-depth 20
python -m tools.gpu.pack ./meepo-encoder data/encoded-with-public --raw data/raw data/public --books tools/openings-scale-screen.txt tools/openings-scale-confirmation.txt --max-records 4096
```

No game IDs in this position corpus: public examples **must** remain train-only; original gold splits take precedence, and same canonical FEN of any held-out root or leaf is rejected. The public importer bounds use and disk; it does not yet resume a partially imported large dump, so import to a fresh directory if interrupted. Real Lichess data has not been downloaded or used for the included smoke.

## Train, checkpoint, resume, and export

```
python -m tools.gpu.train data/encoded runs/v12-512 --config configs/gpu-scale.json --device auto --precision auto
```

Config: width512, 20 epochs, batches of up to 2,048 leaf/static positions, validation after epoch, checkpoint every250 batches. Batch/shard size may be tuned **before** first run. Full training data is streamed from bounded sparse shards; no million-position dense tensor in memory. Shuffle shards and within each shard, retain entire ranking group. Loss combines CP, teacher WDL, known game result and pair ranking; unknown outcomes are not fabricated. The trainer sees validation only, never test. Estimate memory/throughput on your actual accelerator first; 12.39M FP32 model parameters alone are roughly 50 MB, optimizer/gradients and activations need more. The CPU fixture uses width64; it is not a width512 production model.

Resume exact data/model architecture/settings from `last.pt`, extending only total epochs if desired, with `--resume`. Checkpoint includes model, AdamW, scaler, Python/NumPy/Torch RNG states, epoch/cursor, best score and history; SHA binds the immutable config, data and trainer source. Exact CPU interruption parity was verified. No bitwise guarantee on device migration; explicit flag:

```
python -m tools.gpu.train data/encoded runs/v12-512 --config configs/gpu-scale.json --device auto --precision auto --resume runs/v12-512/last.pt --allow-backend-change
```

For a new/expanded data manifest use **warm start** (same width, new optimizer/order): `--warm-start runs/v12-512/best.pt` and a fresh output directory. This is not exact resume. Never load an untrusted checkpoint; safe torch weights-only loading is used.

```
python -m tools.gpu.export runs/v12-512/best.pt runs/v12-512/model.bin
cargo build --release --locked --no-default-features --features gpu-backbone
```

Linux/WSL:

```sh
export MEEPO_NNUE_MODEL="$PWD/runs/v12-512/model.bin"
target/release/meepo gpu-info
python -m tools.gpu.validate data/encoded runs/v12-512/model.bin runs/v12-512/validation.json --engine target/release/meepo --split validation
```

Windows PowerShell:

```powershell
$env:MEEPO_NNUE_MODEL = (Resolve-Path runs/v12-512/model.bin).Path
./target/release/meepo.exe gpu-info
python -m tools.gpu.validate data/encoded runs/v12-512/model.bin runs/v12-512/validation.json --engine ./target/release/meepo.exe --split validation
```

The independent native Rust binary can be used directly by UCI clients; no Python or teacher engine required in play. Missing or malformed model fails closed. The validator uses integer arithmetic and independent material/phase checks; `--parity-positions` controls bounded exact comparisons with Rust. After freezing a selected model, evaluate `--split test` once. MAE/ranking are diagnostics, not game-strength claims.

## Desktop resume or handoff

For a run you own, prepare and verify a portable relative-path manifest. For small runs, include a ZIP; large runs copy listed files instead.

```
python -m tools.gpu.handoff create data/encoded runs/v12-512 configs/gpu-scale.json handoff.json
```

Copy `dataset/` (encoded manifest and all shards/record sidecars, paths in handoff), `run/` (last/best checkpoints and report), `config.json`, and the `source/tools/gpu/` files from the manifest. Or create an archive with `--archive handoff.zip` (bounded default 100 MB uncompressed; choose a deliberate limit only for small safe archive). These contain data and training state, not credentials. Restore into a directory on another machine, verify from your cloned exact branch:

```
python -m tools.gpu.handoff verify path/to/restored/handoff.json path/to/restored
```

Then from the restored directory's `source/`:

```
python -m tools.gpu.train ../dataset ../run --config ../config.json --device auto --precision auto --resume ../run/last.pt --allow-backend-change
```

Use the included verified width64 CPU smoke bundle only to test handoff and accelerator compatibility; with its original two epochs it is already complete. To exercise one more epoch, set `epochs` to 3 in a *copy* of config and resume the copy. For CUDA/HIP, also set `deterministic` to false if the backend rejects deterministic EmbeddingBag; this is an explicit backend migration, not bitwise continuation. Do not confuse that with production width512 training, which must start fresh or use a same-width checkpoint. Exact resume avoids replaying completed optimizer steps; it rereads shards to reach the saved deterministic cursor.

## Fair benchmark

```
python -m tools.gpu.benchmark ./target/release/meepo runs/v12-512/model.bin ./stockfish tools/openings-scale-screen.txt runs/v12-512/paired.json --pgn runs/v12-512/paired.pgn --ms 100 --workers 1
```

Use equivalent per-move nodes (`--nodes`) to isolate search/evaluation behavior, and paired equal wall time (`--ms`) on an uncontended identical machine for actual strength. One thread, matching hash where supported, reversed colors, fresh games, verified legal PGNs, node/time metadata and raw W/D/L. Unfinished ply-cap results are reported separately, never arbitrarily awarded. Confirm with a disjoint held-out opening book, longer clocks and sufficient independent games, genuine opponent binary hash; do not select based on repeatedly opened test. Explicit CPU affinity is Linux only. The four-game smoke is solely an execution check.

See [RESULTS.md](RESULTS.md) for exact smoke numbers, limitations, and provenance.
