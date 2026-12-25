# V13: first independently GPU-trained Meepo evaluator

**Experimental; do not replace the default.** The first width-512 GPU-trained evaluation network works in the Rust engine, but did not reach the requested 90% outright wins against full-strength Stockfish. Only Meepo-generated synthetic chess positions and numeric UCI teacher labels supplied supervision. No pretrained weights, teacher networks, executables or private optimizer state are published here.

## Training and validation

- Base: `c4971bdec0ca053054760e92d2125275102578b9`. Reuse the exact width-512 starter and its [documented source and splits](../v12-gpu/STARTER.md).
- Ubuntu x86-64, RTX 5080 with 16,303 MiB reported VRAM, driver 595.112.07. PyTorch 2.12.0+cu130, BF16 dense head and FP32 sparse accumulation. Successfully verified all 174 kit files, ran two real optimizer steps, then resumed the exact checkpoint and completed 20 epochs / 880 optimizer steps (12,387,842 parameters). Reported epoch times total ~11.7 s, excluding Python startup, the two-step smoke and initial device checks; this is not a general GPU throughput benchmark.
- 82,562 encoded positions in total: 58,824 train, 13,172 validation, 10,566 test. 64,587 static labels and 5,622 move-ranking groups; siblings and games kept in the same split. No test data used for model selection. Validation loss selected **epoch 1 (1.085682)**; final epoch 1.101505. These historical holdouts are not blind evidence of strength.
- The frozen quantized export is `best.mgpu` (22,023,192 bytes, SHA256 `08e96f350d5a0f495fb17c28d088a5d99b3c16d3a4685ee0b4394b47a4219840`). Entire validation and test partitions checked offline; all 1,024 sampled Rust integer evaluations and material/phase values exactly matched the independent validator.
- Validation: 11,360 static positions, mean absolute error 197.59 cp; 569 ranking groups, 41.65% top choice; average ranking regret 45.83 cp. Test: 8,677 static positions, MAE 181.18 cp; 591 ranking groups, 40.27% top choice; regret 46.95 cp. Top-choice agreement is not game win rate.
- Independent publication includes only the evaluation network and aggregate/PGN evidence. Preserve private `last.pt` for exact same-data continuation, `best.pt` for lower-LR warm starts on genuinely different data.

## Matches (December 25, 2026)

| Opponent | Time per move, each | Reversed-color pairs | Wins | Draws | Losses | Unfinished |
|---|---:|---:|---:|---:|---:|---:|
| Stockfish 19 | 50 ms | 12 | 0 | 0 | 24 | 0 |
| Stockfish 19, novel starts | 100 ms | 16 | 0 | 1 | 31 | 0 |
| Meepo default evaluator, same source/search | 50 ms | 12 | 0 | 0 | 24 | 0 |

**0 outright wins in 56 games against SF19**. The only draw was threefold repetition. 80 total games, all legal and finished under the 300-ply cap; no adjudicated draws. Same hardware, one thread and 16 MiB hash per engine, no handicaps, no tablebases, 0 ms configured overhead, paired engines pinned to the same core. Raw PGNs and per-move data are in `evidence.zip`. Median observed response times: 50.47 vs 50.18 ms (SF19), 100.51 vs 100.15 ms (fresh SF19), 50.50 vs 50.50 ms (default); full-strength SF19 median depths 15/17 vs Meepo 10/11. These short control samples measure this fixed build and budget, not universal Elo.

The official SF19 release asset was checked against GitHub's SHA256 and the extracted program matched the prior pinned executable `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`. 50 ms games reused the pre-existing held-back scale-confirmation suite. After freezing the model, 16 additional starts were generated without candidate play using the documented generator and the earlier suite as parent positions. All 16 distinct canonical starting positions had **zero exact overlap** with the 88,184 dataset roots and leaves inspected. This excludes identical starts, not similar opening families.

## Reproduce

```sh
cargo build --release --locked --no-default-features --features gpu-backbone
MEEPO_NNUE_MODEL="$PWD/docs/v13-first-gpu/best.mgpu" ./target/release/meepo
```

Send UCI commands to that executable. No GPU or PyTorch is required for playing. For training, follow the starter kit, then from its source directory:

```sh
python -m tools.gpu.start_starter .. ../run
python -m tools.gpu.start_starter .. ../run --continue-run
python -m tools.gpu.export ../run/best.pt ../run/best.mgpu
```

Use `tools/gpu/validate.py` as a module for full validation/test and `python -m tools.gpu.benchmark` for paired games with the requested model. Extract the preserved openings and match settings from the evidence. To regenerate the novel roots, run `python tools/generate_scale_openings.py "$SF19" tools/openings-scale-confirmation.txt novel-a.txt novel-b.txt --pairs 8` and concatenate. CUDA training was not configured for bitwise determinism across runs. Keep the exact checkpoint/model for absolute reproducibility.

The strongest reproducible takeaway is that the GPU pipeline works and more epochs on this small corpus did not by themselves yield a strong engine. The measured next question is whether broader, deeper original supervision improves held-out ranking and actual head-to-head play.
