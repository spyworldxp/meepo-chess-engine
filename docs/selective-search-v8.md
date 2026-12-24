# Meepo v8 selective-search research

No new default is promoted. Each refinement was independently compared with the same Meepo classic engine and official full-strength Stockfish 19. The target of 90% outright wins remains unmet. This branch includes v7 analysis tools and exposes three opt-in modes.

## Independent Rust experiments

- **Singular:** for an eligible non-root TT move at remaining depth 6+, valid legal move, matching reversible-history context, sufficiently deep exact/lower TT bound, non-mate/clock/material conditions, and no null/ongoing verification, search alternatives with the candidate excluded at reduced depth and a lower threshold derived from the TT score. If alternatives fail low, extend the candidate by one ply. At the excluded node, disable reuse/storage of unrestricted TT bounds, early forward pruning, late reductions, null pass and history feedback; restore the excluded marker and guard even on stop or budget exhaustion. Descendants retain ordinary rules and selective search, but no nested singular verification. All cost is counted against the same limits. This is a heuristic, not proof of a unique move.
- **Adaptive:** at eligible non-PV quiet LMR nodes, adjust the existing reduction by at most one ply according to local quiet history, killer hits and available two-ply static improvement. Every reduced alpha raise retains the full-depth check and PVS logic. No new tactical-capture or mate-window pruning. Original v5 search feedback remains baseline; no continuation table is blended in.
- **Correction:** a bounded online prediction residual keyed by both pawn bitboards, king squares and side-to-move, with checked fingerprint on each cache index. Learn from completed, sufficiently deep, non-root, non-mate, genuinely quiet best-move results; lower/upper bounds update only in their justified direction. Depth-weighted clipped residuals, not teacher positions or copied weights. Correction is clamped to ±160 cp, bypassed in check, null probes, sparse endings and near the draw clock, persists across moves in one game, resets on clear/new game/option change and does not modify the raw evaluation cache. Its 8,192 cells are fixed heuristic state separate from the advertised 16 MiB TT/static-eval budget.

The upstream engine sources informed general ideas in prior source studies. These are original Meepo Rust implementations with unchanged MIT Akimbo model bytes, not ports or wrappers. Three options are intentionally ablated, not combined.

## Paired matches

Eight opening seeds per row with colors reversed, one worker and 16 MiB hash per player, both players pinned to the same CPU per pair, identical movetime budget, no handicap/book/tablebase/time or score adjudication. Stockfish 19 was the genuine official release, verified SHA256, Skill Level=20, UCI_LimitStrength=false. All 128 games completed with rules outcomes. Each row logs hashes, configuration, actual legal moves, depths and response times; PGNs were independently replayed. Different opening/time sets must not be pooled as a single calibrated rating.

| Refinement | Opponent | ms/move | W | D | L | Unfinished | Openings | PGN |
|---|---|---:|---:|---:|---:|---:|---|---|
| singular | Meepo v5 | 50 | 5 | 7 | 4 | 0 | openings-holdout.txt | [v8-singular-v5](matches-v8/v8-singular-v5.pgn) |
| singular | Stockfish 19 | 50 | 0 | 3 | 13 | 0 | openings-neural.txt | [v8-singular-sf](matches-v8/v8-singular-sf.pgn) |
| adaptive | Meepo v5 | 50 | 3 | 5 | 8 | 0 | openings-holdout.txt | [v8-adaptive-v5](matches-v8/v8-adaptive-v5.pgn) |
| adaptive | Stockfish 19 | 50 | 0 | 2 | 14 | 0 | openings-neural.txt | [v8-adaptive-sf](matches-v8/v8-adaptive-sf.pgn) |
| correction | Meepo v5 | 50 | 4 | 8 | 4 | 0 | openings-holdout.txt | [v8-correction-v5](matches-v8/v8-correction-v5.pgn) |
| correction | Stockfish 19 | 50 | 0 | 2 | 14 | 0 | openings-neural.txt | [v8-correction-sf](matches-v8/v8-correction-sf.pgn) |
| singular | Meepo v5 | 100 | 3 | 9 | 4 | 0 | openings-confirmation.txt | [v8-singular-confirm-v5](matches-v8/v8-singular-confirm-v5.pgn) |
| singular | Stockfish 19 | 100 | 0 | 2 | 14 | 0 | openings-confirmation.txt | [v8-singular-confirm-sf](matches-v8/v8-singular-confirm-sf.pgn) |


Singular produced a borderline favorable 50-ms screen against v5, then 3W/9D/4L in the independent 100-ms confirmation; it won **zero** of 32 games against full SF19. Adaptive lost to v5 and correction tied. None establishes improved outright winning rate; the prior classic default is kept.

## Fixed-total-node diagnostics (selected previous losses)

All four policies solve the 12 independently generated mate-in-two positions. Cold-hash 100,000-total-node unrestricted analyses on seven selected real mistakes were compared via a separate SF19 teacher run. Each candidate move and the teacher-selected move were re-evaluated with **100,000 nodes per forced root move**, fresh game/hash, same teacher, no handicap. Non-negative regret = teacher-selected forced score minus candidate forced score clipped at zero. This is a selected failure suite, not a blind strength test; cp label resolution and budget affect estimates, and node/depth definitions are engine-specific.

| Policy | Median completed depth | Mean teacher regret (cp) | Same teacher move |
|---|---:|---:|---:|
| classic | 10 | 57.7 | 2/7 |
| singular | 9 | 22.3 | 2/7 |
| adaptive | 11 | 57.7 | 2/7 |
| correction | 10 | 57.7 | 2/7 |


Singular reduced selected-set mean regret from 57.7 to 22.3 cp, driven by two decisions, but takes more nodes to complete a depth. For the previously diagnosed Italian game, 32...f5, FEN:

    r5k1/1p3p1p/6p1/p2p4/P1nP2P1/1PP2Pnq/2Q3N1/2B1R1K1 b - - 0 32

Classic chooses f5 at 100k, singular chooses Nb6, and both find Nd6 at 500k. Teacher forced regret at 100k moves from 340 cp to 120 cp; Nb6 is still inferior to Nd6. At 500k classic completed depth14 and singular depth13. Correction still finds Nb6 at 500k; adaptive finds Nd6.

Each mode actually engaged on seven 100k queries:

- Singular: 1,411 tests, 726 accepted extensions, 63,161 verification nodes across seven queries (including final incomplete iteration work). This is a material expenditure, not a free ply.
- Adaptive: 707 increases, 15,988 decreases, 52 adjusted reduced moves with subsequent alpha-raise re-search. Tested adaptation overwhelmingly reduced LMR; it did not establish better quality.
- Correction: 86,522 fingerprint hits, 1,200 value-changing updates. Operational counters, not proof of better calibration or games.

## Exact depth-9 four-position benchmark

| Mode | Nodes |
|---|---:|
| v5 classic | 128,489 |
| v8 classic | 128,489 |
| singular | 201,422 |
| adaptive | 141,977 |
| correction | 130,785 |

Classic matched all four scores, PVs and node counts exactly. Shared-host wall times are not interpreted as a speed gain. At depth9 on these positions singular performed 232 verification tests and accepted 75 extensions, spending 13,254 verification nodes; extended work explains why total nodes increased further.

## Correctness and reproducibility

- Default, all Cargo features and no-default-features Rust test suites passed, strict clippy passed (all-targets/all-features and default), formatting/diff checks passed. Tests cover TT-exclusion isolation and restoration under cancellation, bounded correction and key-collision/reset behavior, legal mode switching and UCI terminal responses.
- Standard rules: 64 independent random legal perft positions (334,046 leaves), start perft depth 5 = 4,865,609. Terminal mate/stalemate returns UCI null bestmove; all policies return legal pawn-endgame choices and zero inappropriate singular/correction operations in the tested pawn-only ending. Existing repetition/null/draw guard tests remain.
- [Fixed-node diagnostics](matches-v8/fixed-node-diagnostics.json), all game files and hashes beside the [index](matches-v8/index.json). Exact binary for all v8 matches SHA256 5659ce73b7806dd556ae14043ffb49d1ca985cce41c23209b0f65fb6be73eff8.

Build and test:

    cargo build --release --locked
    cargo test --locked
    cargo test --locked --all-features
    cargo test --locked --no-default-features
    cargo clippy --locked --all-targets --all-features -- -D warnings
    python -m pip install python-chess==1.999
    ./target/release/meepo bench 9 singular
    python tools/verify_refinements.py ./target/release/meepo diagnostics.json --teacher ./stockfish19
    python tools/benchmark_pairs.py ./target/release/meepo ./stockfish19 tools/openings-neural.txt singular-sf.json --candidate-search-refinement singular --ms 50

Only change the documented refinement option to compare another candidate; optionally use --cpus on Linux for independent pinned pairs, and fresh output paths. Default root policy is classic in all matches. Do not combine root and inner-search refinements without a new ablation.

## Decision and larger next direction

Singular extension remains an interesting opt-in because it changed tactical coverage, but its no-win SF outcome and neutral/mixed general matches override selected tactical improvement. Further arbitrary margin/reduction tuning against seven failures risks overfit. Better next steps are stronger independent neural move/position estimation from much larger disjoint whole-game data, direct in-search move regret and root coverage measurement, and a larger held-out paired-match budget with a predeclared promotion gate. A change of engine foundation and license would require a separate decision; it cannot be presented as Meepo beating Stockfish.
