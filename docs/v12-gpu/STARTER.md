# v12 width-512 independent GPU starter

This is a **cold start**, not a trained network and not evidence of game strength. Your GPU needs the appropriate PyTorch wheel and driver; it is not used when generating UCI teacher labels. The desktop starter ZIP contains training source, production config and encoded shards, not teacher binaries, networks, prior model weights or a checkpoint.

## What is in this starter

| Preserved split | Static CP positions | Ranked move groups | Encoded static + candidate positions |
|---|---:|---:|---:|
| Train | 44,550 | 4,462 | 58,824 |
| Validation | 11,360 | 569 | 13,172 |
| Test | 8,677 | 591 | 10,566 |
| Total | 64,587 | 5,622 | 82,562 |

The original historical set was extended with 64 newly generated teacher/learner/mixed games from a separate seed and game-ID range. Those produced 994 raw static records and 245 preference groups at 8,000/24,000 teacher-node budgets. 58 games reached a recorded outcome, six did not. One duplicate was discarded when combining both sources. One root with several candidates is one ranking group, not several games. No algorithmic playing-strength result follows from these counts.

Four Python tests passed; a throwaway CPU FP32 run exercised two real optimizer steps at width 512 (12,387,842 trainable parameters). The GPU-only launcher correctly failed closed on that machine. No CPU-trained weights or optimizer state are included; no GPU training/throughput or Stockfish match is claimed here.

## On a GPU PC

Extract to a new directory, then open a terminal **in that directory**. Use a virtual environment with Python 3.11+, NumPy, python-chess and a hardware-compatible PyTorch install. Pick the wheel from <https://pytorch.org/get-started/locally/>. For example, from an activated environment:

    python -m pip install numpy python-chess
    python verify_kit.py
    cd source
    python -m tools.gpu.start_starter .. ../run

The launcher detects a real CUDA, ROCm/HIP or Intel XPU device, prints its identity, runs two width-512 optimizer steps and saves a checkpoint, or exits without training if only CPU is available. Use a fresh run directory; do not resume the width-64 demo. Then run:

    python -m tools.gpu.start_starter .. ../run --continue-run

Exact same-config resume if interrupted. The training run uses one device, CP labels (including a CP-derived target when real WDL is unknown), measured WDL when present, true game outcomes when present, and move ranking. Preserve the holdout: train and select using training/validation data only. This starter contains historical splits seen in earlier research; it is **not a new blind strength test**. For a win-rate result use fresh paired games on equal clocks, not training loss. No promise of a 90% win rate.

## Rebuild the dataset from the branch

The previously published label archive already lives in the repo. Import reads only the two SHA-pinned label files. Raw legacy WDL, true game outcomes and per-position static teacher node counts were not recorded and stay unknown. Nothing from the older optimizer, sparse caches or network is loaded. Static CP is checked as white CP multiplied by side-to-move sign; each preference group's CP is from the **root side's POV**. Results are not inferred from evaluations. Both historical splits and game IDs are preserved. Per-group ranking teacher budget is the original 24k or 48k, not an invented uniformly deep search.

At the source checkout root:

    python -m tools.gpu.import_legacy docs/v11-body/generated-data.zip work/legacy
    python -m zipfile -e docs/v12-gpu/starter-fresh-64.zip work/fresh
    cargo build --release --locked --no-default-features --features gpu-export
    python -m tools.gpu.pack ./target/release/meepo work/dataset --raw work/legacy work/fresh --books tools/openings-scale-screen.txt tools/openings-scale-confirmation.txt --max-records 8192
    python -m tools.gpu.audit_starter work/dataset work/audit.json --books tools/openings-scale-screen.txt tools/openings-scale-confirmation.txt

On Windows use the .exe binary. The encoder fingerprint is the exact executable's SHA and the dataset fingerprint depends on that SHA; rebuilding with a different compiler/binary can produce a different dataset-manifest hash. Use the actual portable kit for exact resume. Source IDs, raw labels and splits in this release are pinned.

See [starter-audit.json](starter-audit.json) for counts and exact-position overlap checks. The canonical FEN key ignores move counters and nonlegal en-passant targets. The audit independently replays every ranked candidate/PV and compares packed labels, signs, game groups and record counts to the sidecars; it does not fit or test a network or exclude near-duplicate rather than exact positions.
