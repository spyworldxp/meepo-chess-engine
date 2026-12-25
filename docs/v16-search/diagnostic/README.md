# Meepo V16 pre-change diagnostic: stable and V15 losses to Stockfish 19

This is retrospective, bounded failure analysis, not a strength claim or a random
sample of all chess positions. The original matched game series each had
swapped colors and fixed resources; all losses were selected, without
choosing only the dramatic cases. Original games and raw telemetry are
provided, not any proprietary engine executable, NNUE weights or optimizer
checkpoint. The teacher is full Stockfish 19, SHA256
`0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`.
The exact stable source baseline is commit `1113e0d`, locally rebuilt binary
SHA256 `ac5f8619f39f7e5a0f171b46547ad7969b7deafe2dccfb08b98ae7714126d8ed`.

## Protocol

- Entire stable release 100ms series: 16 games, all 16 losses.
- Entire V15 50ms series: 32 games, 31 losses, 1 draw.
- All 48 raw PGN/JSON games independently replayed and exactly matched legal
  terminal outcomes, including the draw; analyze all 47 losses.
- Reserve opening-pair groups by sorted SHA256 of complete opening move
  sequence before scoring (stable 2/8 groups; V15 5/16 groups). No opening
  pair is split between development and holdout within a series.
- Follow actual game history, including opening moves. Scan up to 35 candidate
  turns per loss. Each teacher search is one thread, 16 MiB hash, full Skill
  Level 20 and no UCI_LimitStrength, clear hash, 24,000-node search of all
  legal root moves and a separately constrained search of the played move.
- Coarse candidate screen: root score >= -235, played <= -130 and regret >= 80
  teacher centipawns. Confirm using 180,000 nodes each. First confirmed
  decisive event requires best >= -180, played <= -180, regret >= 120.
  Stop at first confirmed event. A single legal move is not a mistake.
- Every PV is replayed legally. Record original search telemetry, FEN, exact
  move history, teacher best and played variation, depths/nodes and approximate
  short-PV tactical/material characteristics. Tactical classification is a
  heuristic, not a causal diagnosis. Quiet moves can result in tactical losses.
- Different evaluation budgets/engine score normalizations and search noise
  limit precision. The fixed-node teacher's top move is not guaranteed global
  optimum; a restricted alternative can score slightly higher. Regret is
  floored at zero for baseline-choice comparisons.
- A loss without a confirmed event is not evidence of perfect play. Coarse
  screening/35-turn cap can miss a blunder or a series of small mistakes.
  All 21 unconfirmed losses were below -180cp by their final scanned root.

## Findings

- Stable: 7/16 first decisive events (5/12 development, 2/4 reserved).
  All seven played moves were quiet. Median observed regret 185 cp; median
  old candidate depth 8 and 19,051 nodes. 9/16 did not meet the single-event
  criterion and reached a materially worse final root.
- V15: 19/31 events (11/21 development, 8/10 reserved). 13 were quiet.
  Median observed regret 205 cp, old candidate depth 10 and 62,103 nodes.
- One lane analyzed 854 coarse positions, 48 confirmation attempts,
  1,428 total teacher calls and 49,175,900 reported teacher nodes in 64.46 s.
- Exact stable development rerun on the five confirmed development positions:
  32k nodes, median depth 7, 2/5 exact teacher top choices, 82.2 cp mean
  regret, 2/5 reproduce decisive historical choices.
  128k nodes, median depth 11, 3/5 top choices, 37 cp mean regret, 1/5
  reproduce decisive historical choices. Alternative Nd5 was effectively
  equivalent to the finite-budget teacher's Bd7 on game #4.
- Game #3 remains difficult at 128k: white Re2 vs Nf3 in
  `r1b1r1k1/pp2qppp/2pb1n2/3p4/3Pn2N/2NBP2P/PPQ2PP1/2BRR1K1 w - - 11 16`.
  Teacher root restriction: -257 vs -72 cp; continuation Re2 g5 Nf3 g4
  hxg4 Bxg4. Prior bad h6/Na4/Nc7 choices resolve at 32k; Kh8 resolves at
  128k. This supports throughput/depth as an empirical lever, but does not
  establish that any one pruning heuristic caused the hard position.

## Reproduce

Python chess 1.11.2 (python-chess package). Arrange the original files under
the same relative names shown under `source-games/`, place an independently
obtained exact teacher binary at `stockfish/stockfish-linux-x86-64-universal`
relative to the kit, and run:

```sh
mkdir -p /path/to/new-output
python diagnose.py /path/to/kit /path/to/new-output
python compare.py --fixture development.json --engine /path/to/1113e0d   --teacher /path/to/stockfish19 --output /path/to/new-baseline-results.json
```

The generated holdout labels remain separate until the candidate is frozen.
The historical game logs are themselves public research artifacts, so this
is a **reserved diagnostic group**, not a cryptographically blinded external
holdout. Evaluation of a final candidate should include fresh paired games
from genuinely unseen openings and time/node controls. Never claim a
90% win rate from selected positions or this retrospective analysis.

## Frozen candidate follow-up (after paired matches)

Candidate B (commit 529af57) was rejected using development alone. At 32k
nodes mean reference regret rose from 82.2 to 112.8 cp; at 128k from
37.0 to 67.6 cp. The median depth at 128k declined from 11 to 9.
The historical Nc7 tactical error at stable development game #16 returned
at both budgets. No reserved root was used to select B.

Candidate C (commit 5a3aea5, binary SHA256
`0e11a8e1d27f89ffd9cea6c50938606e2a3d9d972641c72578a0ee40d747d7e0`)
was selected and frozen independently before reserved labels were opened.
After paired match runs completed, the same fixed-node protocol evaluated C
and exact stable on 2 stable-source and 8 V15-source confirmed reserved
errors, plus C on the 5 stable development errors. All **30/30 rows**
matched exactly in move, PV, reported node count, depth, and teacher
reference regret; C provides no new fixed-node tactical solutions on
these positions.

| Cohort | Roots | Mean regret at 32k nodes | Mean regret at 128k nodes |
|---|---:|---:|---:|
| Stable development | 5 | 82.2 cp | 37.0 cp |
| Stable reserved | 2 | 69.0 cp | 83.5 cp |
| V15 reserved | 8 | 34.375 cp | 0.375 cp |

These are the same results for stable and C. On stable reserved game #10,
increasing nodes actually reintroduced the historical Bd4+ mistake. On
the eight V15-source reserved roots the stable evaluator/search reduced
one decisive repetition at 32k nodes to none at 128k. These small,
retrospective cohorts are not general Elo measurements. Candidate C
preserves verified diagnostic decisions; the separate matched-game record
does not demonstrate any Stockfish 19 win. Do not claim promotion or
achievement of the 90% target from this evidence.

The reserved group may now be reproduced from `holdout.json` using
`compare.py --fixture holdout.json --source stable-100ms` (or
`--source v15-50ms`), together with the same engine and teacher arguments.
`final-comparison.json` verifies exact matching of every row. No further
tuning was performed after inspecting the reserved results.
