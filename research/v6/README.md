# Meepo v6 research: source-informed search and evaluation experiments

Baseline: Meepo 0.2.0, commit `1113e0da0fbafdc4d8f8b32caa4376baccf7aa81`. The prior result against genuine Stockfish 19 is 1W/3D/44L across three distinct time-control conditions. No claim that the 90% win target was reached. **No experimental default is promoted. The branch records reproducible alternative patch files and evidence; the compiled engine at this branch remains v5.** The strongest new screening result, persistent contextual history, won 5/drew 9/lost 2 vs v5 at 50 ms, then 3W/10D/3L on the independent 100-ms confirmation; it drew four but won none out of 16 against full SF19 at each time control. This is promising for draw resistance, not demonstrated outright-winning improvement.

## Source reviews and implementation boundary

The referenced sources were inspected at pinned revisions by the development team. These are source references, not copied code or embedded rival networks:

- [Stockfish 19](https://github.com/official-stockfish/Stockfish/tree/edb0d9db6731067ec50ce619ff372b463bc4dd5d): staged move picking, searched-move-only feedback, more context-sensitive reductions, grouped TT, threat-aware neural features, independent time management.
- [Triumviratus](https://github.com/Tors3/Triumviratus/tree/36615aa8e976fdf6d152fc1b508e49dbbd28840c): C++ selective search, configurable network evaluation, transposition and history infrastructure.
- [Reckless](https://github.com/codedeliveryservice/Reckless/tree/0e92358f5acd66e5ac77b1bf558202e47c515435): Rust staged picker, contextual learning and piece/threat delta tracking.
- [Pawnocchio](https://github.com/JonathanHallstrom/pawnocchio/tree/bd860905d38bcf4293d66845ad79ce21764abc40): Zig, not Rust; debug full-refresh oracle and sophisticated incremental evaluation, clustered table.
- [GaiaChess](https://github.com/jromang/gaiachess/tree/ef7a57d30c2b88357ee0fe041fa903f62698f65b): Rust alpha-beta, clustered entries, lazy accumulator settling.

These are GPL/AGPL reference codebases. The patches are independently written Rust code derived from Meepo; no external license change is required for these experiments. The existing attributed MIT Akimbo weights are unchanged.

## Results (every paired game archived)

All matches used 8 predetermined openings with reversed colors (16 games per row), equal movetime, one worker and 16 MiB hash each, no engine-strength handicap, no time or score adjudication. Both players of each pair share one pinned logical CPU. Shared host response times vary; the clocks are short, and 16 games are a screen rather than a calibrated strength rating. No pooling of distinct conditions as though they were one match.

| Experiment | Opponent | ms/move | W | D | L | Unfinished | Opening set |
|---|---|---:|---:|---:|---:|---:|---|
| History fix | Meepo v5 | 50 | 2 | 9 | 5 | 0 | openings-holdout.txt |
| Staged picker + history fix | Meepo v5 | 50 | 4 | 7 | 5 | 0 | openings-holdout.txt |
| Staged picker + history fix | Stockfish 19 | 50 | 0 | 1 | 15 | 0 | openings-neural.txt |
| 4-way TT | Meepo v5 | 50 | 3 | 7 | 6 | 0 | openings-holdout.txt |
| 4-way TT | Stockfish 19 | 50 | 0 | 2 | 14 | 0 | openings-neural.txt |
| Fused refresh | Meepo v5 | 100 | 4 | 8 | 4 | 0 | openings-confirmation.txt |
| Persistent contextual history + fix | Meepo v5 | 50 | 5 | 9 | 2 | 0 | openings-holdout.txt |
| Persistent contextual history + fix | Stockfish 19 | 50 | 0 | 4 | 12 | 0 | openings-neural.txt |
| Persistent contextual history + fix | Meepo v5 | 100 | 3 | 10 | 3 | 0 | openings-confirmation.txt |
| Persistent contextual history + fix | Stockfish 19 | 100 | 0 | 4 | 12 | 0 | openings-confirmation.txt |


## What was implemented and learned

- **01 quiet-feedback fix:** compact actually searched quiet moves in the consumed prefix; do not penalize pruned moves. The standalone strength screen was negative.
- **02 staged picker:** return a valid TT move before generating a list, then favourable exchanges/promotions, quiet-history moves, and deferred SEE-unfavourable exchanges. SEE is used only as ordering, not for pruning captures. The lazy generation buffers have stack space and a defensive heap overflow for unusual FENs. Exhaustive candidate-generation comparisons covered 512 random legal positions and explicit castle, promotion, pin, en passant and evasion FENs. No move duplication or drop in those tests. On four depth-7 benchmarks, the picker used 47,025 nodes versus 36,704 in v5; it did not improve the match result. The counters report zero overflow allocations, 2,897 hint yields and 4,451 main cutoffs with 4,013 first-move cutoffs over those four positions. They do not claim elimination of all engine allocations.
- **03 four-way clustered TT:** preserve full reversible-history context plus clock; same board may have independently stored contexts; choose exact context first, otherwise treat an entry as only an ordering hint (no context-mismatched bounds). Depth-/age-aware eviction and budget-preserving sizing. This passed collision, context and standard rules tests; it did not improve the screen.
- **04 fused sparse refresh:** a separate detector-guarded AVX2 kernel, tiled over four 16-lane vectors, mathematically preserves wrapping-i16 additions/subtractions and does not modify weights. Matched 2,048/2,048 independent Akimbo scores and every fixed-depth score/PV/node count. In six interleaved depth-8 runs per binary on one CPU, median 0.3485 s versus baseline 0.264 s, with noisy shared-host timing. No demonstrated improvement; negative optimization.
- **05 persistent contextual history:** tested separately against the v5 baseline after fixing feedback, combining a stored quiet table with a previous-destination / next-piece / destination continuation table, gravity-updated by actual completed quiet searches; both decay by 7/8 at a new root and clear on new game. Not a copied advanced engine history implementation. The extra 128 KiB fixed state is outside the configurable TT/static-eval cache budget.

The 01 and 02 history correction is an accuracy fix in a heuristic, not a move-legality fix. Results do not establish that the old heuristic caused a particular defeat. Every patch independently applies to a fresh clean v5 clone; they are alternatives, not a series.

## Selected tactical failure: root choice and search coverage, not just static score

Real losing FEN:
`r5k1/1p3p1p/6p1/p2p4/P1nP2P1/1PP2Pnq/2Q3N1/2B1R1K1 b - - 0 32`

Cold-hash 20k/100k total-root-node choices: v5 f5/f5; 01 Nb6/f5; 02 Nb6/Nb6; 03 f5/f5; SF19 Nd6/Nd6.

Comparing static value after each candidate move (from Black) to separately searched child positions, each with a fresh hash and its own node budget:

| Black choice | Meepo raw child score | Meepo 100k / 500k | SF19 100k / 500k |
|---|---:|---:|---:|
| Nd6 | −1 | −82 / −210 | −72 / −36 |
| f5 | −108 | −157 / −237 | −152 / −379 |
| Nb6 | −121 | −167 / −205 | −122 / −122 |

At 500k, the Meepo child searches reached depth 13–14, SF19 18–20. Absolute centipawn calibration, node definition and depth are engine-specific; compare within engine and condition. The static network already ranks Nd6 over f5; when given a **separate** 100k-node budget for each move's child, Meepo ranks Nd6 highest. An unrestricted 100k-node root search cannot spend 100k on each alternative. This suggests a root allocation/coverage issue and an unresolved deeper tactical/evaluation issue, not proof of a single bug. A larger budget does not ensure agreement: at 500k, Meepo ranks Nb6 narrowly ahead. Never hard-code the answer or use one selected failure as a blind-strength set.

The exact diagnostic and continuation traces are in `diagnose_root.py` and `evidence/root-diagnostic.json`.

## A larger next step, rather than another random pruning adjustment

1. **Instrument root coverage:** report per-move nodes, settled depth, and fail-low/research results. Add independent `searchmoves`/MultiPV analysis to Meepo and a fixed-total-budget benchmark; compare top-move regret to teacher labels on out-of-sample tactical and strategic positions, not just this Italian move.
2. **Strength and throughput are distinct.** Meepo has a 1,024-lane Akimbo model trained before 2024. The SF19 release reports vastly larger training and richer threat/pawn features. A new independent network with threat and pawn geometry, phase-specific heads, calibrated uncertainty, and millions-to-billions of teacher/self-play positions is a larger principled architecture investment. Training data provenance, compute, integer parity, and held-out validation matter more than claiming another NNUE label. Use reproducible distributed data generation, not upstream network copies with incompatible licenses.
3. **Strength baseline and licensing decision:** official Rust Reckless 0.9.0 won only 2/16, drew 9 and lost 5 against SF19 in the prior equal-50-ms test. Even that top reference engine does not demonstrate 90%. If the user wants an explicitly labelled AGPL Reckless-derived research branch, that would be a different foundation and licensing decision, not a Meepo victory or an independent proprietary engine. Otherwise retain original Meepo search and invest in neural representation, root search, and lean state transitions at scale.

## Reproducing

Use the exact baseline commit. In five separate clean clones, `git apply --check patches/<name>.patch`, then `git apply patches/<name>.patch` and `cargo build --release --locked`. Retain each engine as a separate executable. Use baseline `tools/benchmark_pairs.py` and the opening files corresponding to each result row. For example:

```sh
python tools/benchmark_pairs.py ./candidate ./meepo-v5 tools/openings-confirmation.txt out.json --ms 100 --cpus 0,1,2,3
python tools/benchmark_pairs.py ./candidate ./stockfish19 tools/openings-neural.txt out-sf.json --ms 50 --cpus 0,1,2,3
python diagnose_root.py ./meepo-v5 ./stockfish19 root.json
```

All raw match reports include the executable hashes, legal moves, response times and depths; the PGN exporter independently validated the final board results. A cloud interruption affected the staged-picker/SF attempt before a complete report was saved; the recorded row is a fresh full replay, not a combination of partial games.
