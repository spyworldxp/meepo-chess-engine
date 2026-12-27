# V21: paired game results vs Stockfish 19

All four arms played the same 16 fresh opening positions, once per color. Every game was against the actual unrestricted Stockfish 19; no engine played another Meepo build. The 128 legally replayed games are validation, not training.

| Per-move budget | Meepo build | W / D / L | Outright wins | Score (½ per draw) | Median reported depth, Meepo / SF | Median wall ms, Meepo / SF |
|---|---|---:|---:|---:|---:|---:|
| 16,000 nodes/move | stable | 0 / 1 / 31 | 0.00% | 1.56% | 8 / 14 | 6.8 / 11.3 |
| 16,000 nodes/move | candidate | 0 / 2 / 30 | 0.00% | 3.12% | 8 / 14 | 7.3 / 10.7 |
| 50 ms/move | stable | 0 / 3 / 29 | 0.00% | 4.69% | 11 / 16 | 50.5 / 50.2 |
| 50 ms/move | candidate | 0 / 5 / 27 | 0.00% | 7.81% | 11 / 16 | 50.5 / 50.2 |

**Paired evidence.** Compared with stable on identical openings and colors:
- **16,000 nodes/move:** +1.56 percentage points in score (illustrative 95% paired-opening bootstrap -3.12 to +6.25). 2 opening pairs favored V21, 1 favored stable, and 13 tied. Outright win-rate difference +0.00 points.
- **50 ms/move:** +3.12 percentage points in score (illustrative 95% paired-opening bootstrap -3.12 to +9.38). 3 opening pairs favored V21, 1 favored stable, and 12 tied. Outright win-rate difference +0.00 points.

Match side of the [preregistered gate](protocol.md): **not passed**. The pilot itself never promotes stable. The 90% outright-win target was **not met**. A small panel, especially with few wins, is not an Elo estimate; a zero-width bootstrap for an unobserved type of outcome is not proof it is impossible.

## Verification

- SF19 1 thread, skill 20, strength limiting off, no tablebases. Same 16 MiB hash and resource request per move for both engines in each game, cold hash between games; no opening selection by Meepo. Each timed matched pair used the exact same physical core, with alternating build order. Outcomes replayed independently from PGN using legal game rules, including claimable draws; no adjudication or invented timeout draws.
- Engine-reported depths and last-iteration node counters are not directly comparable across engines. Timed wall response includes operating-system and protocol overhead. See per-move records and percentiles in each summary; a 50ms budget is not a clock-forfeit rule.
- [Preregistered opening book](openings.json) · [Paired comparison incl. transitions](results-paired.json) · [Reproduction commands](panel-reproduce.md).

**16,000 nodes/move**: [stable PGN](stable-nodes-pgn.gz) / [telemetry](stable-nodes-telemetry.json.gz) / [summary, hashes](stable-nodes-summary.json) · [candidate PGN](candidate-nodes-pgn.gz) / [telemetry](candidate-nodes-telemetry.json.gz) / [summary, hashes](candidate-nodes-summary.json)

**50 ms/move**: [stable PGN](stable-time-pgn.gz) / [telemetry](stable-time-telemetry.json.gz) / [summary, hashes](stable-time-summary.json) · [candidate PGN](candidate-time-pgn.gz) / [telemetry](candidate-time-telemetry.json.gz) / [summary, hashes](candidate-time-summary.json)

