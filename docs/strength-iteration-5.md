# Meepo 0.2.0: a stronger engine, not 90% against Stockfish

The 0.2.0 search and evaluator won **1**, drew **3**, and lost **44** across 48 games at three different fixed per-move budgets against unrestricted **Stockfish 19**. The outright win fraction was **1/48 = 2.1%**, not a calibrated population estimate. Budgets and opening families differ: read each row separately. Draws are not wins. The 90% goal is nowhere near met.

One authentic highlight: Meepo won a French Tarrasch as White, exchanging into a queen and bishop ending and finishing with **52.Qg6#**. [Replay that game](matches-v5/first-stockfish19-win.pgn). All published results were independently replayed move by move with python-chess. Checkmates are board results, not clock flags, crashes or evaluation-based adjudications.

## What changed

- Meepo still runs its own Rust search on cozy-chess; it does **not** call or rename a third-party playing engine. The new default interprets the [MIT-licensed, self-play-trained Akimbo v1.0.0 network](../third_party/akimbo/README.md) using Meepo's king-bucket cache. Incremental states survive unrelated positions and changes of orientation. Release inference matched the independent tagged upstream implementation on **1,024/1,024** side-to-move scores.
- Runtime AVX2 on supported x86-64 CPUs, portable scalar output elsewhere. The output weights satisfy the narrow-product bound and the optimized kernel is tested against scalar; no target-native compile flag, neural service or GPU is required.
- Search masks quiescent move batches before expanding captures and promotions; preserves all evasions. It searches fewer low-priority quiet moves at selective nodes, penalizes quiet moves previously failing to cut, and uses stronger verified late reductions, with verification on alpha raises. The handcrafted evaluation from v4 remains selectable via `--no-default-features`; for the **exact old search** check out `f87f6fb`.
- Candidate A changed only the evaluator. Candidate B additionally changed the output kernel and search as above. Candidate C tested check extensions, static exchange pruning and quiescence caching; it failed to beat B (**3W/7D/6L**) and was **not shipped**. Its SF19 attempt was cancelled by a UCI startup timeout before any games and is not reported as a match. The match tool now permits longer startup on busy shared hosts; this does not change per-move budgets.

## Controlled matches

Eight predefined openings per row, each played twice with colors reversed. Both engines in a pair inherited the same logical CPU affinity. Each engine used one search worker and 16 MiB hash, no tablebases/book/pondering; 0 ms overhead where available. Full-strength SF19: `Skill Level=20`, `UCI_LimitStrength=false`. No time-forfeit adjudication. The referee uses `go movetime`, logs actual response time (including IPC), accepts claimable draws, and records uncompleted games separately at 300 plies. Short games on a shared cloud host are noisy and **not** classical-time evidence. This is not an Elo rating or a controlled human-strength scale.

| Candidate | Opponent | ms/move | W | D | L | Unfinished | Win % | Median depth (C/O) | All games |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Evaluator only | Meepo v4 | 50 | 16 | 0 | 0 | 0 | 100.0 | 5.0/6.0 | [PGN](matches-v5/v5-a-v4.pgn) |
| Evaluator only | Stockfish 19 | 50 | 0 | 0 | 16 | 0 | 0.0 | 6/14 | [PGN](matches-v5/v5-a-sf.pgn) |
| Meepo candidate B | Evaluator only | 50 | 9 | 4 | 3 | 0 | 56.25 | 7.0/5.0 | [PGN](matches-v5/v5-b-v5a.pgn) |
| Meepo candidate B | Stockfish 19 | 50 | 1 | 1 | 14 | 0 | 6.25 | 7.0/12.0 | [PGN](matches-v5/v5-b-sf.pgn) |
| Meepo candidate B | Meepo v4 | 100 | 14 | 0 | 2 | 0 | 87.5 | 8/6 | [PGN](matches-v5/v5-b-v4-100.pgn) |
| Meepo candidate B | Stockfish 19 | 250 | 0 | 2 | 14 | 0 | 0.0 | 10/15.0 | [PGN](matches-v5/v5-b-sf-250.pgn) |
| Meepo 0.2.0 | Stockfish 19 | 100 | 0 | 0 | 16 | 0 | 0.0 | 7.0/13.0 | [PGN](matches-v5/v5-release-sf-100.pgn) |
| Rejected candidate C | Meepo candidate B | 50 | 3 | 7 | 6 | 0 | 18.75 | 7.0/8.0 | [PGN](matches-v5/v5-c-b.pgn) |
| Unchanged Akimbo v1.0.0 | Stockfish 19 | 50 | 0 | 3 | 13 | 0 | 0.0 | 8.0/13 | [PGN](matches-v5/v5-comparator-sf.pgn) |
| Official Reckless 0.9.0 | Stockfish 19 | 50 | 2 | 9 | 5 | 0 | 12.5 | 9.0/13 | [PGN](matches-v5/v5-reckless-sf.pgn) |

The unchanged Akimbo and Reckless controls are **not Meepo** and their wins are **not credited to Meepo**. [Reckless v0.9.0](https://github.com/codedeliveryservice/Reckless/releases/tag/v0.9.0) is an external AGPL engine checked against the official release asset digest. It is not bundled, linked, or used to choose moves. [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) is the official release, not a reduced-strength preset. The release executable digest and every test binary hash are in the [machine-readable index](matches-v5/index.json). Raw JSON with all moves, depths, nodes and wall times is stored beside each PGN as `.json.gz`.

At 50 ms in the selected B-vs-Stockfish test, median reported depth was 7 versus 12; at 250 ms it was 10 versus 15. Depth is implementation-specific, so this is a diagnostic, not Elo or proof of an exact five-ply tactical deficit. In a separate **post-game** review, SF19 at 20,000 nodes flagged a drop of at least 160 centipawns from a still-contestable score (at least −180 cp) in the first 45 Meepo moves of 7 of the 14 losses. The median flagged move number was 20. This limited analysis cannot diagnose every loss, but gives seven [concrete regression positions](matches-v5/loss-review.json) for the next search iteration. For example, on move 19 in one Italian opening, the pass evaluated Bb4 as dropping from −58 to −415 cp. Do not hand-code these moves or reuse this diagnostic suite as a blind strength test.

## Reproduce

Rust stable 1.88.0, unmodified release profile; Linux x86-64, AVX2 runtime dispatch. Build the **default** for the released engine; no separate weight downloads. Get the independent UCI binaries from their official releases. Optional Python dependencies only for refereeing:

```sh
cargo build --release --locked
cargo test --locked
cargo test --locked --all-features
cargo test --locked --no-default-features
cargo clippy --locked --all-targets --all-features -- -D warnings
python -m pip install python-chess==1.999
python tools/benchmark_pairs.py ./target/release/meepo ./stockfish19 tools/openings-neural.txt out50.json --ms 50
python tools/benchmark_pairs.py ./target/release/meepo ./stockfish19 tools/openings-confirmation.txt out250.json --ms 250
python tools/benchmark_pairs.py ./target/release/meepo ./stockfish19 tools/openings-smoke.txt out100.json --ms 100
python tools/export_matches.py out100.json out100.pgn "Meepo 0.2.0" "Stockfish 19"
python tools/verify_reference.py ./target/release/meepo --positions 64
python tools/verify_tactics.py ./target/release/meepo --count 6 --nodes 12000
python tools/verify_akimbo.py ./target/release/meepo ./akimbo-v1.0.0 --count 1024
python tools/diagnose_losses.py ./stockfish19 out50.json loss-review.json
```

Optionally pass `--cpus 0,1,2,3` on Linux for four independent pairs, both players pinned to the same CPU within each pair. File names for run outputs must be fresh. Timed outcomes need not be bit-reproducible: compare multiple seeds, opening suites and long enough time controls, and preserve every game. The packaged binary and the selected pre-release B produced identical scores, PVs and node counts on all four depth-6 fixed positions (25,002 total nodes); the separate 100 ms row used the exact packaged binary.

**Next gate:** isolate search failures on the seven flagged positions, measure direct speed and move quality separately, and test changes blind on substantially more paired games at realistic game clocks. A switch to a different engine core/AGPL derivative would be a distinct product and licensing choice, not evidence that Meepo itself achieved the target.
