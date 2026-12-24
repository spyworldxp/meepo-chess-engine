# Meepo v7: threat-aware learning experiments

**Research only.** These opt-in variants descend from Meepo 0.2.0 (commit 1113e0d). The default build, frozen MIT Akimbo weights and chess rules are unchanged. No Stockfish code or parameters are incorporated; the official release supplied search labels over UCI. No target win-rate claim follows from a static error metric.

## Experiments

- **Full residual** (feature `threat-residual`): 192 bounded board measurements, including attacker/victim relation counts, hanging and doubly attacked pieces, pawn structure, king zones and threats, mobility, and relative material. 24 clipped hidden units and a bounded quantized output adjust the frozen score. Original trainable weights: 4,657; file: 9,324 bytes. An AVX2 dot path and scalar fallback are checked against each other.
- **Conditioned residual** (`threat-conditioned`): same architecture trained on errors remaining after a score-only calibration. At inference it **does not apply** the calibration curve: it retains the original score scale used by pruning. Reported offline calibrated and native variants are distinguished.
- **Fused output heads** (`teacher-head` and `teacher-head-uncapped`): original supervised integer offsets to the pretrained network’s 2,048 existing output coefficients, applied once at load. No extra search evaluations, feature computation or per-node neural layers. The second fit uses a more flexible unbounded score-only calibration during training. MIT attribution remains in third_party/akimbo.

## Data and checks

Primary archived corpus plus 10,780 new labels (3,877 tactical) from 160 separately seeded original games at 2,400 SF19 nodes per decision. Training: 43,783 positions in 945 games. Validation: 11,248 positions in 236 games. Independent corpus: 8,566 non-overlapping positions in 190 games. Duplicate position keys excluded; independent corpus not used for optimization. The independent corpus was previously available to project researchers: this is not a blinded external tournament.

Validation selected epoch/gain; exact Python–Rust score parity over 256 positions per mode. Independent python-chess geometry checks covered 265 positions × two perspectives × 66 attack, mobility and victim features, including special moves. 64 independent game-rule positions matched (334,046 leaves). The tests verify functional correctness, not strength.

## Static score-control audit

Teacher-score accuracy is not tournament strength. Conversion of the old engine’s scores to a teacher-specific scale accounts for much of the apparent gain. Equal-capacity controls matter.

| Predictor | Independent MAE (cp) | MAE when raw score is within 300 cp |
|---|---:|---:|
| raw | 301.90 | 81.02 |
| bounded_scale | 200.43 | 56.92 |
| unbounded_score_only | 70.02 | 56.18 |
| full | 205.13 | 63.10 |
| conditioned_native | 240.64 | 83.36 |
| conditioned_calibrated | 152.44 | 57.80 |

## Match results

Each row: the stated opening book, colors reversed, one pinned CPU per pair, 1 thread and 16 MiB hash per player. Full-strength SF19: skill 20 and strength limiting disabled. All outcomes recomputed from legal moves; threefold/fifty-move claims enabled. No score adjudication. Equal-node tests against v5 control speed but **do not** replace equal-clock tests. Small experiments do not establish a general Elo or a 90% outright win rate.

| Run (candidate–opponent) | Budget | Openings | W | D | L | Incomplete |
|---|---|---|---:|---:|---:|---:|
| conditioned-sf19-100 | 100 ms/move | openings-confirmation.txt | 0 | 4 | 12 | 0 |
| conditioned-sf19-50 | 50 ms/move | openings-neural.txt | 0 | 3 | 13 | 0 |
| conditioned-v5-100 | 100 ms/move | openings-confirmation.txt | 1 | 10 | 5 | 0 |
| conditioned-v5-50 | 50 ms/move | openings-holdout.txt | 9 | 5 | 2 | 0 |
| head-sf19-50 | 50 ms/move | openings-neural.txt | 0 | 2 | 14 | 0 |
| head-v5-50 | 50 ms/move | openings-holdout.txt | 1 | 11 | 4 | 0 |
| sf19-50 | 50 ms/move | openings-neural.txt | 0 | 2 | 14 | 0 |
| teacher-head-8000 | 8,000 nodes/move | openings-holdout.txt | 3 | 8 | 5 | 0 |
| threat-conditioned-8000 | 8,000 nodes/move | openings-holdout.txt | 6 | 8 | 2 | 0 |
| threat-full-8000 | 8,000 nodes/move | openings-holdout.txt | 7 | 6 | 3 | 0 |
| uncapped-8000 | 8,000 nodes/move | openings-holdout.txt | 4 | 8 | 4 | 0 |
| uncapped-sf19-50 | 50 ms/move | openings-neural.txt | 0 | 3 | 13 | 0 |
| uncapped-v5-50 | 50 ms/move | openings-holdout.txt | 6 | 5 | 5 | 0 |
| v5-50 | 50 ms/move | openings-holdout.txt | 3 | 6 | 7 | 0 |

## Decision

No variant replaces the default. The explicit conditioned network went 9W/5D/2L against the base at 50 ms but failed the independent 100 ms confirmation (1W/10D/5L). At equal nodes the full and conditioned geometrical variants were promising, but fair timed results and the requested Stockfish win rate did not establish improvement. None won against SF19 in the complete 80-game set of distinct conditions. The unrestricted no-extra-cost head was 6W/5D/5L versus the base at 50 ms and 4W/8D/4L at equal nodes. [Manifest](v7-threat/manifest.json) and [complete game evidence](v7-threat/evidence.zip).

## Reproduction

Use Cargo offline with a populated registry; the project pins cozy-chess. The extra Python scripts require NumPy and SciPy; game harness requires python-chess. Under comparison, give **both** players the same core, threads, hash, opening pair and clock. Separate CPU affinity for other concurrent workers. Host timing is not tournament certification.

```sh
cargo build --release --features threat-residual
cargo build --release --features threat-conditioned
cargo build --release --features teacher-head
cargo build --release --features teacher-head-uncapped
# Builds with no feature additions retain original Meepo 0.2.0 inference.
```

A compressed external research checkpoint contains fresh and prior label sets, SHA256 provenance, the input/output parity cases, complete per-game telemetry and replay-verified PGNs. See tools/generate_threat_labels.py, tools/train_threat.py, tools/control_threat_scale.py, tools/audit_threat_signal.py and tools/train_teacher_head.py for independent training and controls. Upstream weights at third_party/akimbo remain unchanged.

## Limitations

The original 1024-wide evaluator is already strong. The explicit residual changes the search tree and costs about 18% of nodes/second in the depth-8 interleaved benchmark versus v5. Geometric attacks are pseudo-attacks, not pinned-piece legal-move analysis. A no-cost output-head adjustment avoids that inference overhead, not the need for independent game testing. No large-scale self-play training budget or external dataset is assumed. Do not confuse draws, easier opponents, nodes-per-second, and teacher error with wins against Stockfish.
