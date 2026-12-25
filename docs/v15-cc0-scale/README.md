# Meepo v15: 100,000 public evaluation positions, train only

**Decision: research branch only.** V15 outscored its v14 parent on these openings, but failed the actual target: **zero wins in 32 games against unrestricted Stockfish 19**, and zero wins in 32 against default Meepo. The data do not support replacing the default evaluator or claiming general Elo improvement.

## How the engines played

| Opponent | Wins | Draws | Losses | Outright win rate | Score with draws | Opening pairs won / tied / lost |
|---|---:|---:|---:|---:|---:|---:|
| Independent Meepo v14 | 15 | 9 | 8 | 46.9% | 60.9% | 8 / 3 / 5 |
| Default Meepo (Akimbo evaluation) | 0 | 3 | 29 | 0% | 4.7% | 0 / 0 / 16 |
| Stockfish 19 | 0 | 1 | 31 | 0% | 1.6% | 0 / 0 / 16 |

Each opponent played both colors from the same 16 previously unseen balanced opening positions. Each engine got 50 ms per move, one thread and 16 MiB hash. Each game was pinned to a CPU and used the same resources for both sides. All 96 PGNs were independently replayed to legal terminal outcomes; none were adjudicated, unfinished or counted from a ply cap. Raw move telemetry, opening FENs and PGNs are in `evidence.zip`. These results describe 16 paired starts and one fast time control, not a reliable population win rate.

## What changed

The [preregistered protocol](PROTOCOL.md) was committed at `0af002e565eb74f86d0ce8947af4d200d7ef72f2` before fitting. We warm-started independent v14 (commit `fa20f8b48ccabf5d3d6e5eb2db63829addaef9b3`), **not** imported Stockfish or Akimbo weights. Stockfish provides numeric labels for the synthetic games and is a match opponent. The default Meepo engine helped generate some learner trajectories and later served as a match opponent. Its weights were not used to initialize or train the model.

We added a finite prefix of the [Lichess CC0 evaluation database](https://database.lichess.org/#evals): 32 MiB of a 22,553,228,074-byte archive; no full download. Prefix SHA-256 `447ab656c87861b4103de37a53e1da63a1f4900f5da24e7b2af87adf416da020`, HTTP Last-Modified 2026-12-02 07:05:46 GMT, ETag `6b0fc34a-54046f32a`. We decoded 144,586 lines, retained 105,000 eligible records with nonmate CP and depth at least 20, and sampled the first 100,000 acceptable distinct positions. We excluded 19 protected exact positions amongst the first 100,019. In an independent pretraining sign audit on 64 black-to-move positions, a white-perspective interpretation agreed with Stockfish 19 in 64/64, versus 0/64 for treating the raw sign as side-to-move. The public records lack reported game IDs: they are train only, with no invented game outcomes. The finite prefix is not a random sample.

We generated 80 new synthetic games with 32k/96k base/deep node budgets: 1,717 static positions and 410 ranking examples. The 2,127 fresh records had zero matches against either previous full cohort by canonical root/leaf FEN. The combined pack contained **164,235 train** positions (100,000 public + 2,502 new synthetic + 58,824 v13 train replay + 2,909 v14 train replay), **266 validation and 257 test** positions. Each holdout had eight new whole games. The independent final audit found zero exact FEN or provided group-ID overlap across splits, and zero overlap with 68 protected benchmark starts. Similar positions or unknown Lichess game families cannot be ruled out.

The RTX 5080 trained the 12,387,842-parameter, width-512 model with CUDA 13/PyTorch 2.12, BF16, seed 1262512, batch limit 512, learning rate 0.0003. Six epochs took 2,362 optimizer steps; reported epoch times totaled 13.36 seconds, excluding data generation, checkpoint I/O outside those timers, and tournament time. The best validation checkpoint was epoch 1, step 394 (loss 1.410618); the final validation loss was 1.474364. Training did not open the test split. Native Rust and quantized Python scores, material and phase matched exactly on all 523 validation/test positions for each model.

| Held-out metric | Validation v14 → v15 | Test v14 → v15 |
|---|---:|---:|
| Static mean absolute error, centipawns (lower better) | 175.28 → 187.57 | 224.13 → 228.81 |
| Best-move regret, centipawns (lower better) | 20.78 → 25.83 | 38.79 → 36.00 |
| Teacher's top move selected | 50.00% → 47.22% | 38.24% → 44.12% |

The validation ranking cohort contained 36 roots and test 34. Test move ranking improved but static error worsened on both cohorts. More epochs on this same prefix are not justified by the validation history. In the Stockfish match, v15 and Stockfish reported similar median node counts (66,641 vs 66,847) but different median depths (10 vs 16); against default Meepo the depths were 10 vs 11. Depth and node definitions vary by engine, and these observations are across different sides to move, not proof of a search defect. The next useful experiment would profile the same fixed positions, then add phase-balanced examples with deeper ranked moves. The 80 new games required about 259 worker-seconds total on two low-priority workers. At unchanged depth and throughput, 1,000 similar games would take roughly 27 minutes on two workers, plus packing and matches; this is a projection, not a strength guarantee. Freeze a larger new paired book and a longer time control before considering promotion.

## Reproduce and inspect

- `scale-training-data.zip` includes the exact packed training/evaluation shards, original new synthetic game records, source manifest and audits. SHA-256 `005e188cd22a72494e1d53a3600bd4bd6bbb97feb1db96111e9c3321ee221a3b`. Packed dataset manifest SHA-256: `0eb94c7b1f9dad18a54b6dc5f91da6c88950ac7fcd1e57526f0f60f652b5a3ad`.
- `best.mgpu` is the independent quantized runtime network, SHA-256 `dc0d7c485743f06db3d1ab56e05c031ae0fed5c3ecbf35a98664ef0e86f4f270`. The v15 best training checkpoint SHA-256 is `d0b30d15dd7da76bb01aa8b4503197f345e8a8ecdb102d159be51ac6c013f2f6`; full-precision optimizer/checkpoint files are private, not in Git. The trusted v14 warm-start checkpoint SHA-256 is `a913533c45a00a4a08b61a085c36b45d047c9a84c2cdcf1569b688627b63e2c8`.
- `evidence.zip` contains the three match PGNs and per-game JSON, the four quantized metric reports, training logs and audits. No Stockfish executable or third-party weights are included in the pilot artifacts.

Run the exported model on a CPU (no GPU needed for inference):

```sh
cargo build --release --locked --no-default-features --features gpu-backbone
MEEPO_NNUE_MODEL="$PWD/docs/v15-cc0-scale/best.mgpu" ./target/release/meepo
```

Re-run training in a prepared GPU Python environment with the trusted v14 training checkpoint (not its quantized export):

```sh
unzip -q docs/v15-cc0-scale/scale-training-data.zip -d v15-data
python -m tools.gpu.train v15-data/dataset v15-run \
  --config configs/gpu-v15-cc0-scale.json --device cuda --precision bf16 \
  --warm-start /path/to/v14/best.pt
```

The original training backend was not deterministic; the exact quantized output and benchmark evidence are supplied independently of retraining.
