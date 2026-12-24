# Search and endgame improvement report

Baseline: published commit [223bee4](https://github.com/spyworldxp/meepo-chess-engine/commit/223bee44116021dce6efe2de44d471cab7a1048a). Candidate: guarded null-move pruning and bare-king conversion guidance. Rust 1.88.0, x86-64 Linux, release profile in Cargo.toml. Both engines use one search worker and 16 MiB hash. No external models, engine source, or tablebases were used.

## Retained changes

- **Guarded null-move pruning:** at non-root, zero-window, depth >= 4 nodes with static evaluation above beta. Ineligible in check, near the fifty-move threshold or a mate bound, or if the side has fewer than two non-pawn, non-king pieces. No nested null probes. A hypothetical pass cannot claim legal-game repetitions or rule-50 draws, reuse or write TT score bounds, or report a fabricated mate. This is a heuristic; guards reduce (but cannot eliminate) zugzwang risk.
- **Bare-king conversion:** material plus a drive-to-edge/corner bonus and friendly king proximity. For bishop-and-knight, prefer the bishop-colored corners. This supplements rather than replaces the general evaluator, does not produce mate scores and is not a tablebase. Ordinary material-sparse draws still use the unchanged rules; KNNK is not declared an automatic draw.
- **Repeatable comparisons:** a hand-entered eight-opening set with swapped colors, optional JSON reports containing executable SHA-256s, actual moves, node/depth and response-time samples per side, separate unfinished games, and a seeded bare-king conversion test.

## Fixed-depth measurements

All four scores match the baseline at each indicated depth.

| Depth | Baseline nodes | Candidate nodes | Change |
|---|---:|---:|---:|
| 6 | 516,058 | 488,673 | -5.3% |
| 7 | 1,677,605 | 1,603,883 | -4.4% |

Five interleaved depth-6 runs pinned to one logical CPU:

| Engine | Times (ms) | Median |
|---|---|---:|
| Baseline | 414, 478, 614, 468, 481 | 478 |
| Candidate | 416, 420, 531, 448, 584 | 448 |

Median elapsed time improved 6.3% on this shared host. This is not an Elo measure.

## Bare-king conversion

Six reproducibly seeded valid positions per material class (seed 2401), alternating strong side's color, each at 4,000 nodes per move. The **same baseline engine** defends against both the baseline and candidate. Count only real checkmates before the 100-ply cap:

| Ending | Baseline | Candidate |
|---|---:|---:|
| KQK | 1/6 | 6/6 |
| KRK | 2/6 | 5/6 |
| KBBK | 0/6 | 2/6 |
| KBNK | 0/6 | 0/6 |
| **All** | **3/24** | **13/24** |

Bishop/knight mate remains unsolved under this budget. These positions measure conversion, not whole-game Elo.

## Whole-game paired matches

Each of the eight opening lines in `tools/openings-smoke.txt` was played twice with colors swapped. No uncompleted games; claimable draws taken immediately. Both engines got the same node or time budget. Candidate results:

| Per-move budget | W | D | L | Score | Median completed depth (candidate / baseline) |
|---|---:|---:|---:|---:|---:|
| 16,000 nodes | 3 | 7 | 6 | 40.6% | 5 / 4 |
| 12 ms | 9 | 2 | 5 | 62.5% | 5 / 5 |

Median wall response measured by the referee in the timed run: 13.60 ms candidate, 13.58 ms baseline (includes process overhead). The results are **mixed**: fixed-time performance was favorable in this sample, while fixed-node play was weaker. Sixteen games per condition are insufficient to estimate meaningful Elo or claim general superiority. No comparison to newer Stockfish is implied.

The experimental static-exchange ordering variant was excluded: depth-6 nodes increased to 633,981, and its 3,000-node smoke match was 6W/4D/6L. The stack-backed move-list experiment also was excluded: median 558 ms vs baseline 478 ms. They are not part of this release.

## Reproduce

Build the baseline and candidate independently with `cargo build --release --locked`, save each executable, and install the optional referee `python-chess==1.999` in a virtual environment.

```sh
python tools/verify_reference.py ./candidate --reference ./baseline --positions 64 --nodes 16000 --openings tools/openings-smoke.txt --report nodes.json
python tools/verify_reference.py ./candidate --reference ./baseline --positions 0 --movetime-ms 12 --openings tools/openings-smoke.txt --report time.json
python tools/verify_endgames.py ./candidate ./baseline --count 6 --nodes 4000 --seed 2401
./baseline bench 6
./candidate bench 6
./baseline bench 7
./candidate bench 7
```

The match runner requires a fresh report path to avoid overwriting prior evidence. For statistical tuning, expand the opening set and budgets, separate development and held-out test positions, and retain raw report files. Do not rank engines from a smoke match. Future work: improve bishop/knight conversion, validate capture/continuation history and search pruning in isolated match experiments, train independent NNUE on validated self-play data, and assess optional parallel search after single-core strength is established.
