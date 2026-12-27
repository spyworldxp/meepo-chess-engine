# Meepo native Rust, Stage 4: selective search safety

2026-12-28 MYT. This is the `board-core` UCI engine on `research/v23-stage4-safety`, not the top-level stable engine. Base: Stage 3 `31f3fa5c9cac4120917ed5068262611d56fa222c`. No NNUE, training, SMP or post-search mate verifier. Main and previous research branches are untouched.

## Changes, in order

|Commit|Default Stage 4 UCI option|What the search now does|
|---|---|---|
|e7a79ae|PVS|First move full window, later moves scout; an in-window alpha improvement gets a full-window re-search.|
|4ae7e44|CheckExtension|A checked main-search node gets one more ply, including a checked main horizon. Checked qsearch continuations stay in qsearch. Unresolved work at the 96-ply ceiling aborts the iteration rather than inventing a score.|
|2bd128b|NullMove|Only sufficiently deep, non-PV (one-point window), nonchecked positions with static eval at least beta. Requires two own non-pawn, non-king pieces, opposing non-pawn material and pawns on both sides. Skips near the 50-move boundary and mate windows. Clears EP, updates the hash, resets the synthetic clock and fences off prior game repetitions. No TT access, learned cutoffs, or second null throughout the synthetic subtree. Ignores mate-band null results; returns only a non-mate beta bound.|
|66ce264|LMR|From the fourth move at depth 3+, reduce only quiet, nonchecking moves outside check. Captures, en passant, promotions and castling are not reduced. Reduce one ply less in PV and one less if the moved side pressures the enemy king's neighboring squares (including discovered attacks). Reduced probes beating alpha, or returning a mate-band value, are always searched again at full depth.|
|dc8355c|Quiescence|Explicit leaf modes. In check search legal evasions with no stand pat; otherwise stand pat then search captures, en passant and all promotions. Disabling quiescence requests a static leaf only after true terminal/draw checks; check extension remains independently configurable.|

All five were tested separately before the next implementation step. Search remains single-threaded, with fixed-capacity state. Selective search is not mathematically equivalent to full minimax. With NullMove or LMR enabled, TT entries order moves only; no selective bound is trusted as a transferable proof. Changing the four advanced toggles clears old TT/ordering state; quiescence semantics are tagged separately. Disable the four new switches (retain Stage 3's quiescence setting) to reproduce Stage 3. Stage 2 and 3 executables retain their original defaults.

## Reproduction

From this directory:

```sh
cargo fmt --all --check
cargo clippy --offline --locked --all-targets -- -D warnings
cargo test --offline --locked -- --nocapture --test-threads=2
cargo test --release --offline --locked -- --nocapture --test-threads=2
cargo build --release --offline --locked --bins
# Independent client, python-chess chess module 1.11.2
python tools/stage2_uci_oracle.py target/release/meepo-stage4 --seed 0x5334 --positions 128
# STAGE3 is the pinned Stage 3 release executable
python tools/stage3_uci_parity.py "$STAGE3" target/release/meepo-stage4 --pvs-only
fastchess --compliance ./target/release/meepo-stage4
python3 tests/test_compare_sprt.py
target/release/meepo-stage4 bench 5
target/release/meepo-stage4 bench 5 PVS=false CheckExtension=false NullMove=false LMR=false
```

**77 tests passed / 0 failed in each of debug and release** (44 library, 6 binary unit, 4 allocation, 23 UCI integration). Format and Clippy passed. All 14 unchanged perft counts matched exactly:

|Position|d1|d2|d3|d4|d5|
|---|--:|--:|--:|--:|--:|
|Start|20|400|8,902|197,281|4,865,609|
|Supplied Kiwipete|48|2,039|97,862|4,085,603|not requested|
|Supplied rook ending|14|191|2,812|43,238|674,624|

- All previous make/unmake, incremental hash, minimax, SEE, mate-score TT ply conversion, stalemate, material, repetition and fifty-move tests passed. All-on verified mate in 1/2/3 and best defense against mate for both QS on and off, against the exhaustive fixtures.
- Independent tests: all four new features off reproduced exact prior binary nodes, best move and score on five golden configurations; PVS alone had equal scores and legal moves vs Stage 3 on 40/40 fixed-depth positions without QS and 8/8 with QS (subset). On default Stage 4, an independent python-chess protocol client saw 128/128 legal moves at 256 nodes and 2/2 correct terminal no-move responses.
- Tests triggered PVS re-search, checked extensions, null probes/cutoffs, LMR reductions and full-depth re-searches, and all four root underpromotion/promotion choices. Tested synthetic pass EP/hash, cancellation cleanup, history isolation, no null on pawn-only zugzwang candidates, protected king-zone attacks and no reduction for evasions, captures, EP or promotions. There is no claim these conservative guards eliminate every theoretical zugzwang.
- Real UCI process: independent options, warm TT mode changes, depth/nodes/clocks, asynchronous stop, and last-completed-depth results all passed. Actual fastchess compliance: **40/40 steps**. Real search allocations: **0 at depth 5 (5,881 nodes)**; **0 with a 257-node abort**. Stage 3's allocator and fixed-depth tests remain green.
- The existing `tools/compare-sprt.sh` two-build SPRT harness contract passed 5/5. For SPRT supply distinct color-paired EPD openings for the declared maximum number of pairs; help and dry-run preflight are available. No SPRT verdict or Elo estimate is claimed by this stage.

## Fixed-depth speed is mixed

Same three fixed FENs, single Linux logical CPU 17, 10 alternating fresh-process runs per executable and depth after warm-up. No tournament was running during these measurements. Node totals identical across runs at each setting. Timings are local medians; timed interval does not include startup. Raw trials: [bench.tsv](validation/stage4/bench.tsv). Reproduce with `python3 validation/stage4/bench.py "$STAGE3" target/release/meepo-stage4 new-bench.tsv --cpu 17` (use an available CPU).

|Depth|Build|Nodes|Median time|Median nodes/s|
|---:|---|---:|---:|---:|
|5|Stage 3|36,908|24 ms|1,478,234|
|5|Stage 4|25,352|18.5 ms|1,336,483|
|6|Stage 3|113,993|85.5 ms|1,324,946|
|6|Stage 4|157,218|126 ms|1,245,745|

At depth 5 Stage 4 searched less; at depth 6 it searched **more** and took approximately 47% longer. These depth targets are not interchangeable in meaning: checks can extend the horizon, and quiet moves may be reduced. With the four advanced switches off and quiescence on, Stage 4 reproduced the Stage 3 depth-5 bench exactly (36,908 nodes). No general speedup or playing-strength gain is established.

## Playing result vs full Stockfish 19

Four distinct color-swapped EPD openings, 2s + 20ms/move **for each side**, one thread each, 16 MiB Hash, no strength handicap, no score/resignation adjudication, same CPU 19 and runner (fastchess alpha 1.8.3). Clock margin zero; 200-move cap not reached. No Meepo-vs-Meepo games, NNUE training, or rating test occurred.

|Build vs Stockfish 19|Wins|Draws|Losses|Time/illegal forfeits|
|---|---:|---:|---:|---:|
|Pinned Stage 3|0|0|8|0|
|Qualified Stage 4|0|0|8|0|

Every loss was by checkmate. **Stage 4 did not demonstrate a stronger match result or meet the 90% outright-win objective.** Eight games per build are a small protocol/competition smoke, not a conclusive ranking of the two Meepo builds. The exact qualified Stage 4 binary hash starts `d4675b91`; an earlier candidate (`b6803610`) also played the same eight games, separately archived and **not pooled**. See the [recorded Stage 3 PGN](validation/stage4/paired-sf19/stage3.pgn), [final Stage 4 PGN](validation/stage4/qualified-stage4-sf19/stage4.pgn) and [reproduction script](validation/stage4/run-sf19-paired.sh).

Stage 4 stops here. Before Stage 5, decide which licensed NNUE network/format to use or train, and identify approved training data, labels and compute. Do not begin Stage 5 or Lazy SMP without approval.
