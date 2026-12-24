# V12 verification report — pipeline prototype, December 24, 2026

Base: exact v11 `e3c7399cdb4fe623b69428713ed24b5c687a7132`. Research branch `research/v12-gpu-backbone`; independent architecture, default remains prior evaluator. Full GPU-capable trainer, not a trained GPU production engine.

## Actual executed evidence

* CPU-only PyTorch 2.9.1+cpu, numpy 2.3.5, python-chess 1.11.2. CUDA/HIP/XPU accelerators not exposed. No paid services, no user desktop compute, no accelerator-run claim.
* Four generated shards, 20 original teacher/self-play/mixed synthetic games. Genuine Stockfish 19 teacher SHA256 `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`; Meepo v5 learner SHA256 `f9ce11b1e59f83691f70fc718d78a4ae56aca4c03733fe43c9d3a137a4044b28`. Tiny 4k/8k node CP/deep budgets, not production settings. 152 static +39 ranking records generated. 190 accepted, one exact cross-split conflict dropped, 278 evaluated positions in total (train 150 records/218 positions, validation 20/31, test 20/29). Test/validation opening root exclusions loaded from 24 listed benchmark roots. All games truncated at tiny 65-ply cap or otherwise nonterminal; no real result labels present, actual teacher WDL is present. Smoke white-to-move static labels are overrepresented (train 103 white,17 black before dedup; validation 8/8; test 16/0); use odd stride and large balanced corpus in production.
* All generated raw shard/manifest SHA values and encoded dataset SHA unchanged after re-run. Dataset SHA256 `dd7d0a9bc82153f5a36c7464c654555e8736dc621187d6b77dd3e3bca9af3448`.
* CPU width64 backbone, 1,548,482 trainable parameters, 2 epochs, 24 optimizer steps, validation loss 1.4217871605651453. Exact deterministic interruption at step3, head/transformer/model tensors, optimizer tensors, RNG and validation history identical to full run; exported model bytes identical. Model SHA256 `9f4602fcccff89dbe83969ec341b134ab5de5ad7b42c18f86fb65f443096116b` and 2,752,920 bytes. Training fingerprint `6b7d80aec714a85d74a25af8d4143c46ff28fc6a8d4b945c5d123614df963e95`. Checkpoint SHA `740201674b4e8f1ab9af7624f465b22cc9792ac0ea48c7ac520f27286c4a3953`. CPU run took roughly 1.7 sec for two epochs excluding process startup and checkpoint checks; no production throughput extrapolation.
* Standalone Rust build using `--no-default-features --features gpu-backbone` (no Akimbo anchor), SHA256 `ce9e7a7528dbb04ea5cb01f43529cd88ed7ee99916336fcc08c555be5a7703d9`. 21 actual Rust tests pass (7 unit, 11 integration,3 protocol), strict Clippy passed. Existing default 21 executable tests and v11 body 24 executable tests pass independently after geometry refactoring. Two Python unit tests cover gradients across all four loss branches (including synthetic known game outcomes), CPU/device errors; compile checks pass. Missing and malformed model rejected. A synthetic zero-width512 parameter file loaded and evaluated starting position 0; this verified the format dimensions only, no zero model is published.

| Frozen quantized smoke | Validation | Test |
| --- | ---: | ---: |
| Static positions | 16 | 16 |
| CP MAE | 65.625 | 87.0 |
| Teacher WDL-labelled points | 16 | 16 |
| WDL CE | 1.2803 | 1.1185 |
| Ranking roots | 4 | 4 |
| Best-move fraction | 3/4 | 1/4 |
| Average regret (CP) | 4.25 | 61.75 |
| Exact integer Rust ↔ Python, cache ↔ full | 31/31 | 29/29 |
| Material/phase parity | 31/31 | 29/29 |

Those are tiny and imbalanced diagnostic samples, not evidence of strength.

* Portable paired UCI harness execution, same frozen exported width64 smoke vs v5, two openings reversed colors, 500 nodes/move, 1 thread, 16MiB hash, 80-ply cap; **1W / 0D / 2L / 1 unfinished**, not enough games or depth for strength. Complete legal PGN replay verified; unfinished is not adjudicated. CPU host steal on assigned cores was 37.9% and 43.2%. Fixed nodes were used for functionality; do not infer equal-time strength. No new genuine SF19 opponent match for this width64 smoke; SF19 was label teacher. Existing v11 strength remained poor; no model is promoted.
* Optional CC0-format ingestion exercised with two **synthetic** records, not actual Lichess corpus. Exact held-out FEN rejected; one novel black-to-move sample admitted train only (white CP +100 correctly normalized to -100); held-out counts identical. Actual training dataset contains exclusively generated original positions, no private/user games or external networks. Authoritative source docs linked in [README](README.md).
* Portable handoff archive contains 43 verified relative-path files, 37,388,221 bytes before compression. SHA256 `f7339ffd8bb9d0c3ab571a70308b5ce58ffc8cba4c60488e6d1bfdc91362769f`. Manifest SHA256 `dbeb42f9678d600c67d0e12d0fe33051e9deef1c2c78aaf2127995dd5de77087`. Extracted elsewhere, verified every SHA/size, started relocated trainer on same CPU checkpoint, resumed successfully at epoch2/step24 with exact immutable fingerprint (already at trained epoch limit; no extra training). Separate portable checkpoint bundle provides last/best state; Git evidence doesn't need to duplicate large Torch files.

## Reproduce the exact tiny smoke configuration

Build/extract teacher and v5 baseline matching hashes in the manifests. To regenerate the exact synthetic dataset from scratch rather than unpacking archived raw output:

```
python -m tools.gpu.generate ./stockfish ./meepo-v5 tools/openings-holdout.txt data/raw --shards 0:4 --workers 4 --games-per-shard 5 --game-offset 500000 --seed 817291 --nodes 4000 --deep-nodes 8000 --nomination-nodes 3000 --leaf-nodes 2000 --play-nodes 700 --opening-nodes 1200 --positions-per-game 8 --max-plies 65 --min-ply 12 --stride 4 --ranking-every 3 --max-cp 1600
python -m tools.gpu.pack ./meepo-encoder data/encoded --raw data/raw --books tools/openings-scale-screen.txt tools/openings-scale-confirmation.txt --max-records 16
python -m tools.gpu.train data/encoded runs/smoke --config configs/gpu-smoke.json --device cpu --precision fp32
python -m tools.gpu.train data/encoded runs/smoke-resume --config configs/gpu-smoke.json --device cpu --precision fp32 --stop-after-steps 3
python -m tools.gpu.train data/encoded runs/smoke-resume --config configs/gpu-smoke.json --device cpu --precision fp32 --resume runs/smoke-resume/last.pt
```

Rust encoder binary hash, code, numpy all need match for an identical manifest; the encoded fixture is archived for exact replay on another machine. See smoke logs and complete raw/encoded records in `evidence.zip`. Model weights are generated by the original neural trainer and optional opt-in only. The inherited repository contains separate MIT-licensed Akimbo asset with attribution; no Stockfish nets, teacher binaries, proprietary data, credentials or machine secrets are included in V12-derived evidence.

## Scale next

Run a real width512 CUDA/HIP-compatible hardware smoke, including optimizer, AMP and export/parity checks, before multi-day work. Generate accepted 1M+ original positions with deeper teacher and balanced game groups; increase toward 10M+ and beyond on actual throughput and holdout evidence. Data quality, independent full-backbone training, architecture, search quality and real long-clock paired WDL all matter. Fix geometry and model numerics before training, calibrate from validation, freeze blind test. No fixed hardware budget or training recipe guarantees 90% outright wins vs unrestricted latest Stockfish. V12 provides a usable protocol and code path, not that achieved outcome.
