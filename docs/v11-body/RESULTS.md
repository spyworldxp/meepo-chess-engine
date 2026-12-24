# Meepo v11: original incremental neural body results

Independent trainable 128-wide sparse body with 8 canonical king buckets, 42 piece/pawn/threat/king-ring maps, factorized shared+bucket embedding training, and two tapered heads. Frozen MIT Akimbo is the anchor; no teacher network/code copied. Default stays unchanged.

## Learning and exact model parity

Training corpus: 43,781 static train, 11,248 validation, 8,565 independent static positions; 5,377 previous deeper ranking roots for preference supervision. New independent ranking test 244 roots/775 legal candidate paths, excluded from all model selection.
The common validation-only selection chose **raw** with score -0.0003009 vs zero; prior objective variants are preserved in the fit reports. Selection is frozen before independent testing and games.
Independent static MAE: base 301.930 cp → body 301.765 cp. The separate score-only calibration control gives 70.226 cp, and calibrated body gives 70.235 cp. The large remaining score-scale issue means raw teacher MAE is not an Elo result.
Fresh deeper ranking: best move agreement 58.20% → 58.20%; regret 23.746 → 23.648 cp; pair cross entropy 0.5422048 → 0.5421773.
Exact Python integer/Rust native score parity: 8565 static + 775 fresh candidate leaf cases, with cache-vs-full native cross-check. Independent feature geometry matched 768 positions/1,536 perspectives. Rust tests, strict lint and 64 reference legal positions passed.

## Incremental cost

Zero-body fixed-depth control exactly reproduces frozen v5 nodes and PV. Median process CPU NPS relative to base: zero-body 92.5%; selected body 88.4%. CPU-time and wall-clock data, plus cache-vs-full reconstruction timings, are archived. Candidate trees may differ, so zero control is the pure same-workload cost check.

## Matched games

Twelve paired reversed-color openings per row; one thread, 16 MiB hash, unrestricted Stockfish 19. CPU-affinity and host steal snapshots archived; >20% host steal is flagged and retained. Equal node comparisons separate evaluation strength from per-node time cost.

| Opponent | Budget | W | D | L | Incomplete |
|---|---|---:|---:|---:|---:|
| v5 | 8000 nodes/move | 6 | 10 | 8 | 0 |
| v5 | 50 ms/move | 1 | 11 | 12 | 0 |
| v5 | 100 ms/move | 6 | 10 | 8 | 0 |
| sf19 | 50 ms/move | 0 | 3 | 21 | 0 |
| sf19 | 100 ms/move | 0 | 2 | 22 | 0 |
| sf19 | 8000 nodes/move | 0 | 1 | 23 | 0 |

## Decision

Outright verified SF19 clock-game wins: 0 across the two distinct clock/opening sets. A separately predeclared deterministic equal-node target comparison is auxiliary and not pooled with these results. The prototype stays opt-in; the differences are not evidence of 90% wins.
Host steal flags: body-v5-50, body-v5-100, body-sf19-50. Preserve all original outcomes; no timing repeats were claimed. The SF19 100ms set remained below the predefined 20% per-core flag. Deterministic equal-node target games are independent of scheduler steal.

**No promotion.** The actual paired games show no strength gain against frozen v5 or Stockfish 19, despite the exact incremental engineering improvement. The 9,340 independent integer parity cases validate implementation correctness, not engine Elo.

## Next major investment
This CPU-only cloud can build and test a functional original Rust feature body, generate modest synthetic teacher/self-play data, run reproducible checkpoints, verify sparse incremental integer inference and perform compact benchmark matches. Its 9 logical CPUs, 9.7 GiB RAM, variable host steal and absence of an exposed GPU are not enough to establish a world-class neural backbone or credible high-Elo long-clock performance.
A materially different next effort should train a full original backbone, not a small gated residual on a frozen anchor: start with **millions or more** independently generated positions and game-disjoint validation, teacher WDL/value plus game-outcome and reliable deeper move-choice objectives, learned king/threat features and optimized incremental accumulators. Use appropriate accelerators and sufficient data-generation compute if authorized. Measure every intervention with legal balanced color-reversed pairs, independent opening sets, high-quality longer time controls and statistically powered tests; compact 50/100ms screens are diagnostic only. Neither larger models nor more compute guarantee 90% outright wins against unrestricted Stockfish.

The separate resumable training checkpoint (45,452,760 bytes, SHA-256 4ad17e08543a8efa137fb87680b329471c24a7cb6434f08b29f4361fe9a36e45) retains the selected optimizer state, exact sparse matrices, original synthetic labels, alternate model weights and trainer. The Git tree retains deploy weights, source, original data and all match evidence.

[Architecture and reproducible training](README.md) · [Generated original corpus](generated-data.zip) · [Full verification evidence](evidence.zip) · [Manifest](manifest.json)
