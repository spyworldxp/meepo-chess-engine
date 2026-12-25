# Meepo V17: much deeper training, a real quiet-choice improvement, not a 90% win rate

**Research only.** V17 model B was pretrained from the original V15 research checkpoint, with larger phase-balanced CC0 data and deeper original move-ranking supervision. The targeted persistent V16 quiet-defense error now chooses Nf3 at both fixed budgets instead of Re2. New deep held-out ranking regret improved **21.0% versus V15**, but earlier static test error worsened. In fresh final paired games versus full Stockfish 19, V17 won **0/32 (0.00%) outright**, drew 3, lost 29, unfinished 0. The user's 90% target remains unmet; no stable-main promotion.

## Actual data and compute

| Cohort | Measured result |
|---|---|
| Public Lichess CC0 | 1,000,000 independently audited novel train-only static positions; 2,749,108 complete decoded lines, legal depth >=20, early300k/mid400k/late300k, white500k/black500k. 261.42 MiB verified contiguous archive prefix (32 MiB reused), no full archive. |
| Original deeper ranking | 1,000 generated trajectories, 774 distinct accepted ranking roots, 2,301 labelled PV leaves, 589,409,900 actual SF19 teacher nodes; 256k nominal per label, median depth18 (14–42). Accepted opening304/middle252/endgame218. 83 genuine terminal/917 capped unfinished trajectories; no fabricated outcomes. |
| Reserved fresh deep holdouts | Train622 roots/1,849 leaves, validation74/218, test78/234. Exact all-PV/root/leaf and whole-game audit. |
| Final public retained after conservative protection | 999,440 unique static positions (560 exact deep-trajectory/PV reservation collisions excluded); early299,440/middle400,000/late300,000. |
| Prior V15 replay | 540 existing training records removed for benchmark protection and 515 for new deep reservation; no changes to historical source files. |
| Final combined dataset | A train 1,162,617 encoded positions; B train 1,164,466 encoded positions, 5,818 ranking groups, real validation/test. Cross-split position/game overlap zero. |

Original generation took 901.68s on one low-priority CPU lane; bounded public acquisition + pack used the other lane only. Official CC0 provenance, source ETag/actual Last-Modified (Dec 2 2026), range receipts, checksum manifests and portable scripts in [public-evidence](public-evidence/README.md). [Deep ranking evidence ZIP](v17-deep-ranking-evidence.zip) includes original raw/games/manifests, teacher labels, legal audits, derived packed components, scripts and checksums. No public archive, unknown game outcome, teacher executable or private full-precision model/optimizer checkpoint is committed.

Exact prior V15 warm-start exposure audit: zero known actual reserved decisive V16 root overlaps and zero among 150 confirmed teacher PV keys; 15 broader old trajectory keys did overlap historical replay, conservatively removed going forward, and unknown historical training exposure cannot be unlearned. V17 final opening roots and fresh game split entirely separate, not tuned against results.

### Actual RTX 5080 training

- CUDA 13 / PyTorch 2.12.0 BF16 on RTX 5080, 12,387,842 learned parameters, 512-position maximum batch. Guarded GPU telemetry: peak sampled VRAM 2,057/16,303 MiB, temp 42°C, max utilization 47%, RAM minimum 26,419 MiB; no fallback, resource stop, driver change, or paid compute.
- A broad warm-start: 3 epochs, 7,042 optimizer steps. B deeper-refinement fresh optimizer: 2 epochs, 4,894 optimizer steps with explicit 12 presentations/epoch of **only** 622 new ranking train groups. Prior/replay and public records once per epoch; no val/test repeats. Combined 5,857,461 nominal example presentations including repeated groups, not unique new records.
- Epoch timers A (11.22/10.16/10.14s), B (11.64/11.08s). GPU guarded stage wall times 35.2s / 25.1s including setup/checkpoints/sampling. Private full-precision best/last checkpoints kept locally; original portable own quantized exports [A](models/A.mgpu) and [B](models/B.mgpu) with exact hashes/manifests are included.

## Validation and frozen diagnostic

| Evaluation | V15 | V17 A | V17 B |
|---|---:|---:|---:|
| Fresh deep validation regret, 74 roots (cp lower better) | 37.07 | 39.01 | 30.16 |
| Fresh deep validation top choice | 37.84% | 43.24% | 44.59% |
| Prior static validation MAE, 152 positions | 187.57 | 161.57 | 171.66 |
| Fresh deep test regret, 78 roots (only after freeze) | 32.55 | Not selected | 25.72 |
| Fresh deep test top choice | 47.44% | Not selected | 53.85% |
| Prior static test MAE, 150 positions | 228.81 | Not selected | 247.61 |

B selected solely by validation. Fixed optional stable blend rejected on preregistered gate: deep regret anchor 18.49→hybrid 19.59, speed cost 1.40× fixed-depth; static MAE improved but could not justify search cost. No hybrid match or promotion. Quantized Python/Rust parity exact 484/484 validation and 491/491 test per scored model. V16 original C exact throughput changes retained on V15 feature-aware search, default score/PV/nodes parity against V16 C 4/4 depth10 and V15 evaluator runtime 4/4 depth8.

On the persistent V16 development hard #3 quiet-defense position: B Nf3 / Nf3 at 32k/128k, teacher regret 0/0cp, while V15 chose Qb3 / a4 with 419/187cp. V16 stable previously chose Re2 even at 128k (185cp regret); this is a meaningful targeted correction, not general chess superiority.

| V16 diagnostic cohort | V15 regret 32k/128k | B regret 32k/128k | Stable V16 comparison 32k/128k |
|---|---:|---:|---:|
| 5 stable development hard positions | 178.20/118.60 | 94.80/60.80 | 82.2/37 |
| 2 stable reserved roots | 213.00/213.00 | 168.50/129.00 | 69/83.5 |
| 8 V15 reserved roots | 215.00/197.88 | 96.62/88.12 | 34.375/0.375 |

Finite-node teacher diagnostic is retrospective; no exact general best-play claim. Stable evaluator remains stronger on these cohorts overall. See [V16 diagnosis and actual prior benchmark](https://github.com/spyworldxp/meepo-chess-engine/tree/research/v16-search-loss-diagnosis/docs/v16-search/diagnostic) for complete earlier evidence.

## Separate screen (four opening pairs)

| Opponent | Budget | W/D/L/U | Outright win rate | Score among completed | Median completed depth C/O | PGN |
|---|---|---:|---:|---:|---:|---|
| V17 B standalone vs Stable Meepo | 16,000 nodes | 1/0/7/0 | 12.50% | 12.50% | 7/8 | [PGN](screen/screen-standalone-stable-16000n.pgn) |
| V17 B standalone vs Stable Meepo | 50 ms | 0/2/6/0 | 0.00% | 12.50% | 10/11 | [PGN](screen/screen-standalone-stable-50ms.pgn) |
| V17 B standalone vs V15 evaluator same C-search runtime | 16,000 nodes | 2/4/1/1 | 25.00% | 57.14% | 7/7 | [PGN](screen/screen-standalone-v15-16000n.pgn) |
| V17 B standalone vs V15 evaluator same C-search runtime | 50 ms | 4/3/1/0 | 50.00% | 68.75% | 10/10 | [PGN](screen/screen-standalone-v15-50ms.pgn) |

## Unused final book (eight new opening pairs per row)

| Opponent | Budget | W/D/L/U | Outright win rate | Score among completed | Median completed depth C/O | PGN |
|---|---|---:|---:|---:|---:|---|
| V17 B standalone vs Stockfish 19 | 16,000 nodes | 0/0/16/0 | 0.00% | 0.00% | 7/14 | [PGN](matches/final-SF19-16000n.pgn) |
| V17 B standalone vs Stockfish 19 | 50 ms | 0/3/13/0 | 0.00% | 9.38% | 10/15 | [PGN](matches/final-SF19-50ms.pgn) |
| V17 B standalone vs Stable Meepo | 16,000 nodes | 0/2/14/0 | 0.00% | 6.25% | 7/8 | [PGN](matches/final-stable-16000n.pgn) |
| V17 B standalone vs Stable Meepo | 50 ms | 0/2/14/0 | 0.00% | 6.25% | 10/11 | [PGN](matches/final-stable-50ms.pgn) |
| Stable Meepo vs Stockfish 19 | 16,000 nodes | 0/2/14/0 | 0.00% | 6.25% | 7/14 | [PGN](matches/stable-SF19-16000n.pgn) |
| Stable Meepo vs Stockfish 19 | 50 ms | 0/3/13/0 | 0.00% | 9.38% | 11/15 | [PGN](matches/stable-SF19-50ms.pgn) |

Both colors for each predeclared root, one thread per engine and 16MiB hash, zero move overhead, full-strength Stockfish 19 Skill20 and no strength limit, no external opening book or tablebases. 128 total games, 1 unfinished at 300-ply cap (not draws or wins). All results independently PGN parsed/replayed; no evaluation adjudication. One/two low-priority CPU lanes pinned 18/19, sequential timed rows, no concurrent label/training load. Lane busy sample 99.1–100.0%, max CPU steal 0.0%, host load1 2.17–4.53. Node counts are implementation-specific; recorded completed-iteration UCI depth/nodes and wall response differ. Score excludes unfinished, outright win fraction includes all scheduled games in denominator. Small samples and fast budgets do not imply calibrated Elo or the requested 90%.

## Reproduction and verification

- [Protocol](PROTOCOL.md), [leakage amendment](LEAKAGE-AMENDMENT.md), [frozen opening audit](opening-audit.json), [finalist](FINALIST.json), [machine-readable verification](verification.json). Model/control binary SHA256, all matches raw telemetry and PGNs, exact configs, protected-position/checkpoint/export manifests included. Base V15 commit 7dbd6c77, verified V16 C search-only changes, exact stable main comparator 1113e0d. Finalist frozen before new test/diagnostic/final paired games at `6780d4db2d048b621a311036b6693ef8f3990a3a`.
- Rust locked/offline tests counts {'default': 22, 'all-features': 34, 'no-default-features': 20, 'hybrid': 25, 'standalone': 22}; Python10 including actual real-encoder leakage and train-only repeat tests; fmt/clippy clean. Actual finalist 64 independent perft positions/334,046 leaves, 24/24 mate-in-two. V17 model weights own training, existing licensed anchor not changed.
- Full reference [Stockfish 19 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) actual universal binary SHA256 `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`. Prior V15 exact model SHA256 `dc0d7c485743f06db3d1ab56e05c031ae0fed5c3ecbf35a98664ef0e86f4f270`. No bundled teacher or proprietary checkpoints.

Rebuild (from this branch, Rust1.100.1):
```sh
cargo build --release --locked --no-default-features --features gpu-backbone
MEEPO_NNUE_MODEL="$PWD/docs/v17-research/models/B.mgpu" ./target/release/meepo
# Recreate corpus using public evidence and deep original ZIP, prior V15 encoded replay,
# explicit protected FEN audit; merge with tools.gpu.v17_merge as documented.
# Train on an actual RTX CUDA device using tools.gpu.v17_guarded_train and the two gpu-v17 configs.
nice -n 15 python tools/v17_benchmark.py ./target/release/meepo /path/to/stockfish19 docs/v17-research/final-openings.txt fresh-result --candidate-model docs/v17-research/models/B.mgpu --pairs 8 --ms 50 --cpus 18,19
```
Use `--nodes 16000` for separate equal-node match, different output prefixes, permitted distinct CPU IDs. Reuse identical frozen books and real full-strength SF19, and compare both color pairs. Additional training requires exact source archive version and retained prior replay; no guarantee of same externally changing CDN file. Local optimizer checkpoints/private data retained owner-side, not committed. Timed results not guaranteed bit-identical; do not promote without independent matched-win evidence.
