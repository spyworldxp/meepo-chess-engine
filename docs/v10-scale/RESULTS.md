# Meepo v10: scaled original move preference training

This is an opt-in research branch. Default Meepo v0.2.0 is unchanged. No claim of 90% wins against Stockfish 19.

## Corpus: 5,377 retained roots
Generated 5,388 roots across 480 atomic two-game shards; independently replayed 17,217 candidate PVs. Earlier original data and raw benchmark opening FENs were excluded. No external game corpus or teacher weights copied. Exact root/leaf overlap across train/validation/test: **0**.

| Split | Roots | Games | Candidate PVs | Deep labels | Tactical roots |
|---|---:|---:|---:|---:|---:|
| test | 563 | 94 | 1800 | 563 | 234 |
| validation | 541 | 93 | 1720 | 541 | 228 |
| train | 4273 | 744 | 13662 | 2703 | 1807 |

## Learning results

| Model | Changed quarter-unit weights | Split | Teacher-best choice baseline → adapter | Regret cp baseline → adapter | Pair CE baseline → adapter |
|---|---:|---|---|---|---|
| global | 231 | validation | 56.0% → 56.0% | 22.36 → 22.88 | 0.60884 → 0.60884 |
| global | 231 | test | 55.1% → 55.1% | 22.34 → 22.15 | 0.54567 → 0.54528 |
| phase | 0 | validation | 56.0% → 56.0% | 22.36 → 22.36 | 0.60884 → 0.60884 |
| phase | 0 | test | 55.1% → 55.1% | 22.34 → 22.34 | 0.54567 → 0.54567 |

Fixed-tree teacher ranking is a diagnostic, not evidence of stronger play. Exact quantized parity cases and the validation grid are in the evidence archive.

## Complete paired games

Twelve new opening pairs per row, reversed colors, one thread, 16 MiB hash. Stockfish 19 skill 20 and strength limit disabled. Equal-node games are auxiliary; at 300 plies a live game stays explicitly incomplete. Every raw game and PGN was independently replayed. Host CPU steal snapshots and per-move response times are archived; high VM contention is flagged, never silently removed based on results.

| Candidate/opponent | Budget | W | D | L | Incomplete |
|---|---|---:|---:|---:|---:|
| global-v5 | 50 ms/move | 6 | 13 | 5 | 0 |
| global-v5 | 100 ms/move | 5 | 13 | 6 | 0 |
| global-sf19 | 50 ms/move | 0 | 2 | 22 | 0 |
| global-sf19 | 100 ms/move | 0 | 4 | 20 | 0 |
| global-v5 | 8000 nodes/move | 6 | 12 | 6 | 0 |
| phase-v5 | 50 ms/move | 6 | 9 | 9 | 0 |
| phase-v5 | 100 ms/move | 7 | 9 | 8 | 0 |
| phase-sf19 | 50 ms/move | 0 | 3 | 21 | 0 |
| phase-sf19 | 100 ms/move | 0 | 4 | 20 | 0 |
| phase-v5 | 8000 nodes/move | 8 | 8 | 8 | 0 |

## Decision

**Do not promote.** The learned global head won 0/24 at 50 ms and 0/24 at 100 ms against unrestricted Stockfish 19. These are separate opening/time sets, not one homogeneous match. The learned candidate also failed to demonstrate strength against frozen Meepo at equal nodes or equal clock.
The phase architecture selected zero deltas in validation. Its 0/24 and 0/24 SF19 wins belong to the unchanged-evaluation control, not a trained improvement. At equal nodes all 12 reversed opening pairs reproduced identical board move sequences.
Host steal exceeded the predefined 20% flag in: global-sf19-100, phase-v5-100, phase-sf19-50, phase-sf19-100. Originals are retained without outcome-based exclusion. A post-run CPU-load preflight remained high; repeats were not claimed. Timing-sensitive results under contention have reduced precision; the under-threshold 50ms learned SF19 screen and deterministic equal-node comparisons independently show no demonstrated improvement.
A materially different next research step is training a larger original neural feature representation and optimized incremental updates, rather than more tiny frozen output adapters; this needs substantially broader independent data and rigorous engine matches.

All variants remain experimental. Distinct time controls and opening sets are not pooled into one strength estimate.

## Reproduce

See [pipeline and training instructions](README.md), the frozen [match script](../../tools/run_scale_research.sh), and exact input and output digests in [manifest.json](manifest.json).
[Generated original positions and raw shard data](generated-data.zip) · [complete match records, PGNs, validation grid and parity](evidence.zip).
