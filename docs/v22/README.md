# Meepo V22: threat-aware defense

**Decision: research only.** V22 finished **0 wins, 14 draws, 86 losses** in 100 games against unrestricted Stockfish 19. Stable scored **0 wins, 12 draws, 88 losses** on the same openings, colors and resource settings. The redesign fixes a demonstrated forced mate and an independent quiet-defense error, but did not establish better match strength. Outright win rate was **0%**, not the target of 90%. Main remains on `1113e0d`. No fitted model or self-play was involved.

## What changed

Meepo still uses its native Rust alpha-beta search and unchanged bundled Akimbo evaluation. Instead of treating every plausible quiet move as safe when normal search runs out of depth, it challenges selected proposed root moves with a separate legal short-mate proof. A quiet attacking idea can start the proof; **every legal defense must fail** before Meepo rejects the move. Only then does normal search choose another real move. Unproved is not safe. Both searches share the same time, node and cancellation limits. [Design and limits](design.md) · [Rust proof](../../src/threat.rs) · [root integration](../../src/search.rs).

## Chess evidence

- **Known loss, 16k nodes:** stable selected **22...Ra7?**; after **23.g6!** all 33 legal replies lose to mate in three or less. V22 selected **22...c4**, which independent exhaustive enumeration confirms avoids that short mate. Stockfish chose **22...Bxg5**. Escaping this mate is not proof of a draw or best play. [All legal branches](known-root.json).
- **Fresh quiet defense:** from `8/5k2/n2p4/3N4/8/8/2q5/K7 w - - 0 1`, stable played **Nb6**, allowing a forced mate in two. V22 played **Nb4**; Stockfish picked **Ne3**. Those are the only two moves that escape this short mate. On the frozen 40-position set, this was the only 16k change from stable: quiet defense **7/8 → 8/8**, quiet attack **6/6**, checking tactics **6/6**, KPK **8/8**, and 12-position mean SF-relative regret **11.58 cp** unchanged. At 50 ms both got all eight defenses. One changed decision is not an Elo claim. [Frozen positions](diagnostics-roots.json) · [per-position answers and timing](diagnostics-results.json).
- **Fixed depth:** four-position depth-11 workload took median 0.275 seconds for stable and 0.276 for V22 at identical 638,250 visited nodes. This mostly unchallenged workload alone does not measure cost on dangerous boards. All six preregistered diagnostic gates passed; that authorized full external games, not promotion.

## External validation

200 completed and legally replayed games: 100 V22 vs SF19 and 100 stable vs SF19. No build played another Meepo. The same 25 new opening roots were played from both colors at each resource setting; one thread, 16 MiB hash, full-strength SF skill 20 with limiting off, no tablebases and no adjudications. Draw claims follow python-chess. These are validation games, not training data or a calibrated rating.

| Budget per move | Build | W / D / L | Outright wins | Half-point score | Median reported depth, Meepo / SF |
|---|---|---:|---:|---:|---:|
| 16,000 nodes | stable | 0 / 8 / 42 | 0.0% | 8.0% | 8 / 14 |
| 16,000 nodes | candidate | 0 / 7 / 43 | 0.0% | 7.0% | 8 / 14 |
| 50 ms | stable | 0 / 4 / 46 | 0.0% | 4.0% | 11 / 16 |
| 50 ms | candidate | 0 / 7 / 43 | 0.0% | 7.0% | 11 / 16 |

Matched half-point score difference (V22 minus stable), resampling whole opening pairs:
- **16,000 nodes:** -1.0 percentage points (illustrative paired 95% interval -3.0 to +0.0); 0 openings favored V22, 1 stable, 24 tied.
- **50 ms:** +3.0 percentage points (illustrative paired 95% interval -3.0 to +10.0); 5 openings favored V22, 3 stable, 17 tied.

**What the proof stage actually did in games:**
- **16,000 nodes:** examined 389 of 2,312 candidate turns, enforced at least one veto on 16 turns across 13 games. Proofs used 0.152% of actual candidate nodes; equal-node percentages are not CPU percentages.
- **50 ms:** examined 470 of 2,436 candidate turns, enforced at least one veto on 18 turns across 15 games. Proofs used 0.018% of actual candidate nodes; equal-node percentages are not CPU percentages.

## Decision and next experiment

Keep the legal threat verifier on this research branch; do not promote it as a stronger playing release. A short-mate veto can correct genuine tactical errors without repairing the ordinary choices that led into bad positions. A separate retrospective screen across four fixed-node losses found no single move crossing from ≥−150 to ≤−300 cp under the retrospective 32k-node teacher test. At the first move whose child was evaluated at −300 cp or worse, the starting estimates were already **−245 to −279 cp**; V22 made **zero threat probes** on each of those four turns. This suggests investigating earlier non-mating decisions, not reflexively increasing the king-threat budget. Four examples do not explain the whole match. [All screened moves and limits](loss-samples.json).

Before further training, locate early non-mating mistakes by examining the change in the difference between Meepo’s move and alternative quiet defenses along full games, rather than demanding one dramatic threshold crossing. Use deeper independent child evaluations and fresh game-level holdouts. A follow-on search design should spend extra work on at most a few competing defenses in *recoverable* positions; keep exact short-mate handling as a separate safety mechanism. Do not reuse this panel to claim a successful tuned follow-up.

## Verification and reproduction

- Locked Rust tests: **27 default, 30 all features, 24 no-default**. Strict Clippy, formatting and Git whitespace checks passed. Includes proof interruption/rollback, history isolation, actual versus enforced vetoes, mate/stalemate and claim handling. Reference perft: start depth 5 = **4,865,609**, Kiwipete depth 4 = **4,085,603**; 64 independent legal positions matched **334,046** leaves; generated mate-in-two **24/24**.
- Source freeze [8a683d3](https://github.com/spyworldxp/meepo-chess-engine/commit/8a683d327dfc03c66e5884489da932b304cc236e). Candidate release SHA-256 `09435a6b56da944f156e137aab5782505233ce09a0fd05c9cb3f909520eed3a0`. All evidence from local CPU; no GPU training, paid compute, or tuning on these validation games.
- [Preregistered match rules](protocol.md) · [frozen diagnostics](diagnostics-protocol.md) · [certificate audit](diagnostics-audit.json) · [frozen openings](openings.json) · [paired results](results-paired.json) · [proof-node telemetry totals](proof-usage.json) · [reproduction and commands](reproduce.md).

**16,000 nodes**: [stable PGNs](stable-nodes-pgn.gz) / [per-move telemetry](stable-nodes-telemetry.json.gz) / [summary](stable-nodes-summary.json) · [candidate PGNs](candidate-nodes-pgn.gz) / [per-move telemetry](candidate-nodes-telemetry.json.gz) / [summary](candidate-nodes-summary.json)
**50 ms**: [stable PGNs](stable-time-pgn.gz) / [per-move telemetry](stable-time-telemetry.json.gz) / [summary](stable-time-summary.json) · [candidate PGNs](candidate-time-pgn.gz) / [per-move telemetry](candidate-time-telemetry.json.gz) / [summary](candidate-time-summary.json)
