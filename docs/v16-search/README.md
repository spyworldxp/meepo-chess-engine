# Meepo V16 search research: faster, not stronger by match evidence

**Decision: research branch only; do not promote.** Final C executes the same search decisions at equal nodes on tested lines and is **5.7% faster in the fixed-depth workload**. Against stable Meepo it scored 50% at both budgets. It won **0/32** games against unrestricted Stockfish 19 (five draws, 27 losses). The requested 90% outright win rate remains unmet.

## Controlled games

Eight fresh opening roots, both colors, one search worker and 16 MiB hash. All 96 PGNs independently parsed and replayed to legal terminal outcomes under the referee's immediate claimable-draw policy; none unfinished, none adjudicated. Equal 50 ms or equal 16,000 nominal nodes, Stockfish Skill Level 20, UCI_LimitStrength=false, no engine opening book or tablebases. Outright win is W/games; score includes draws as half. This small short-budget pilot is not a calibrated Elo rating.

| Match | Budget | W/D/L | Outright wins | Score | Median completed depth C/O | Games |
|---|---|---:|---:|---:|---:|---:|---|
| V16 C vs stable Meepo | 50 ms/move | 5 / 6 / 5 | 31.25% | 50.00% | 11/11 | [PGN](matches/C-stable-50ms.pgn) |
| V16 C vs stable Meepo | 16,000 nodes/move | 6 / 4 / 6 | 37.50% | 50.00% | 8/8 | [PGN](matches/C-stable-16000n.pgn) |
| V16 C vs Stockfish 19 | 50 ms/move | 0 / 2 / 14 | 0.00% | 6.25% | 10/15 | [PGN](matches/C-SF19-50ms.pgn) |
| Stable Meepo vs Stockfish 19 (control) | 50 ms/move | 0 / 1 / 15 | 0.00% | 3.12% | 11/15 | [PGN](matches/stable-SF19-50ms.pgn) |
| V16 C vs Stockfish 19 | 16,000 nodes/move | 0 / 3 / 13 | 0.00% | 9.38% | 7/14 | [PGN](matches/C-SF19-16000n.pgn) |
| Stable Meepo vs Stockfish 19 (control) | 16,000 nodes/move | 0 / 3 / 13 | 0.00% | 9.38% | 7/14 | [PGN](matches/stable-SF19-16000n.pgn) |

- At equal nodes C/stable **all 8 color pairs replayed identical complete move sequences**. Against SF19 C and stable produced **16/16 identical full game lines**. At 50 ms C/stable median reported completed-iteration nodes 73,659.5 vs 69,887.5 (+5.4%), response time 50.58 vs 50.57ms. Against SF19 one additional draw relative to stable 50ms control does not demonstrate improved playing strength.
- Linux host 20 logical CPUs; two low-priority lanes pinned to distinct physical cores (logical 18/19), one thread for each engine and both sides on the same CPU in each lane. Sequential six rows took 149.7s. Sampled lane busy 98.9–100.0%, CPU steal max 0.0%, host one-minute load 1.82–4.40. No concurrent diagnostic/search-training load. Engine-reported depth/nodes/time are last reported iteration; wall response includes IPC. Node definitions and completed depth vary between engines.
- [Opening audit](opening-audit.json): 57 balanced teacher-only continuation candidates, one known text-FEN overlap excluded; eight selected zero exact overlap across 56 prior book lines, 387 prior game replays, 193,409 accessible prior raw text FENs. Initial common roots were rejected for prior overlaps. Unknown upstream training and encoded-only data not claimed audited. [Preregistered procedure](PROTOCOL.md) and book frozen before candidate evaluation.

## Diagnosis and variants

[Retrospective diagnostic](diagnostic/README.md): all 16 published stable losses and 31 V15 losses, not selected highlights. 24k-node coarse and 180k-node confirmation found a decisive single move (best >= -180cp, played <= -180cp, loss >=120cp) in 7/16 stable and 19/31 V15 losses. All seven stable decisive moves were quiet; 13/19 V15 were quiet. Prior stable search was frequently depth-starved. Exact stable development rerun five roots at 32k→128k nodes reduced mean teacher regret 82.2→37cp, resolving four original bad choices except Re2. Teacher finite-node assessments are not proof of objective optimal play.

| Variant | Development result | Decision |
|---|---|---|
| A: inline moves, single-pass quiescence, AVX2 row updates | Exact scores/PVs/nodes but median depth12 0.580s vs 0.542s stable (slower) | Rejected |
| B: A plus directional aspiration retries and conservative PV/history reductions | Mean teacher regret 112.8 vs 82.2cp at 32k, 67.6 vs 37cp at 128k; median depth 9 vs 11 at 128k. Re2 not cured, Nc7 regressed | Rejected |
| C: stable evaluator and heuristics, exact reciprocal TT slot indexing, lazy legal generation | Exact 1,053,692-node depth12 workload, 4/4 identical scores/PVs; five alternating median 0.547s vs 0.578s (+5.7% throughput, 5.4% lower elapsed) | Frozen; no promotion |

[Amendment](AMENDMENT.md) frozen before held-out games or reserved diagnosis labels. C preserves the arbitrary-slot modulo through precomputed reciprocal plus final correction (identical buckets/replacement), safely tests legal existence before reverse-futility and null cutoff, and avoids duplicate generation in surviving quiescence nodes while preserving terminal/draw precedence. Existing evaluator, aspiration and reduction policy unchanged. No external playing engine, new weights, or imported search implementation. Exact final freeze diagnostic: **30/30 identical stable moves, PVs, depth, reported nodes and teacher regret** across 15 fixed roots at 32k/128k (5 stable development, 2 reserved stable, 8 reserved V15). Hard Re2 unchanged.

## Verification and reproduction

- Rust 1.100.1 portable release locked/offline. C 22 default, 26 all-feature, 20 no-default tests passed (stop/reuse, standard rules, terminal precedence, hypothetical null and 500,000 reciprocal random-key comparisons). Format/diff check and strict clippy clean; independent 64 seeded perft positions/334,046 leaves matched; mate-in-two 24/24.
- Stable binary SHA256 `ac5f8619f39f7e5a0f171b46547ad7969b7deafe2dccfb08b98ae7714126d8ed`; C `0e11a8e1d27f89ffd9cea6c50938606e2a3d9d972641c72578a0ee40d747d7e0`. Genuine [Stockfish 19 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) universal binary SHA256 `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`; UCI Stockfish 19, full strength. Official archive digest from release metadata `9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f`. No Stockfish executable, imported model, or private training checkpoint committed.
- [Verification JSON](verification.json) includes raw per-row summaries, exact binary hashes, tests, CPU observations. `matches/*.json.gz` contains all moves and telemetry, `*.pgn` independently replayed. `diagnostic/` contains original source games, fixed-root comparisons and teacher diagnostics, with checksum manifest.

```sh
git worktree add --detach ../meepo-stable 1113e0da0fbafdc4d8f8b32caa4376baccf7aa81
(cd ../meepo-stable && cargo build --release --locked)
cargo build --release --locked
cargo test --locked
cargo test --locked --all-features
cargo test --locked --no-default-features
cargo clippy --locked --all-targets --all-features -- -D warnings
python tools/verify_reference.py ./target/release/meepo --positions 64
python tools/verify_tactics.py ./target/release/meepo --count 12 --nodes 16000
nice -n 15 python tools/v16_benchmark.py ./target/release/meepo ../meepo-stable/target/release/meepo docs/v16-search/openings.txt fresh-output --ms 50 --cpus 18,19
```

Run the other matrix rows with the relevant binary, new output prefixes, `--nodes 16000` or `--ms 50`, and permitted physical-core-distinct CPU IDs. Requires python-chess 1.11.2 and externally obtained genuine Stockfish. Timed results are noisy and not bit-identical by guarantee. Future work must show actual matched wins before promotion; main remains stable.
