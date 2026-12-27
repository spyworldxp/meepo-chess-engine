# Meepo V21: the tactical search got cheaper, not demonstrably stronger

**Do not promote.** At 16,000 nodes/move the new Rust search scored **0 wins, 2 draws, 30 losses** against unrestricted Stockfish 19. At 50 ms/move it scored **0 wins, 5 draws, 27 losses**. Compared with stable on the same positions, it gained three draws across 64 games but no outright win. Both paired score-difference intervals include zero. The target of 90% outright wins is unmet; no calibrated Elo claim. Stable main and all earlier versions were left intact.

## What happens over the board

On a past V20 training-game position, stable and V21 each play **22...Ra7?** from a fresh 16k-node search. Both report −1.06 pawns, not a forced mate. **23.g6!** is a quiet pawn push: of Black’s 33 legal replies, 22 allow **24.Qh7#**; the other 11 allow **24.Qh7+ Kf8 25.Qh8#**. An independent exhaustive legal search proved mate in three, ruled out mate in one and two, and replayed every defender branch. This is a *cold replay*: the historical training game actually continued **22...c4**, not Ra7. Exhaustive tests rule out this same short mate after ...c4, ...Bf6 and ...Bxg5; that does not prove any saves the game.

At 64k nodes stable switched to ...c4; V21 switched to ...Bf6. Stockfish found ...Bxg5 already at 16k and retained it through one million nodes. At 16k Meepo's deepest **completed** iteration was depth five on this position, while the longest forced mating lines require six plies from before ...Ra7. Two quiet moves (g6 and on some lines Qh8#) matter. Seeing more captures, or measuring that they are cheaper, does not ensure Meepo sees a quiet threat. Selective search, the static evaluation and different node conventions all affect the result. This is one proven failure, not the cause of every loss. [Position, proof tree, alternatives and four budgets](forced-mate.json) · [independent verifier](../../tools/v21/forced_mate.py).

## What changed and what it buys

Source freeze **dde7e45** on stable **1113e0d**. No model retraining: the evaluation, neural weights, alpha-beta framework, limitations and game rules remained fixed. The candidate adds (1) a dedicated, draw-context-safe transposition cache for tactical leaf searches, charged to the existing Hash budget, and (2) bounded, legal material-exchange analysis to move doubtful captures behind ordinary quiet moves without deleting them. The ordering changes which moves the pre-existing selective search reaches; a static loss can still be a good sacrifice. [Hypothesis and safeguards](architecture.md) · [source and prior-experiment audit](references.md).

Four fixed workload positions, equal depth 11, median of five release runs. Different decisions and pruning change the tree: these are **not** like-for-like NPS or Elo. On 24 other fixed positions (eight in each trajectory third, drawn from older training games), we measured all four engines plus Stockfish on the **same side to move** at 16k. Distinct chosen moves and the deeper teacher’s choice were separately re-evaluated from the children with Stockfish at 128k each. Regret means mean loss relative to the best of those observed alternatives, after clipping scores at ±1,000 cp; not perfect play or an independent Elo test.

| Search | Total depth-11 nodes | Median elapsed | Mean regret (24 roots) | Same move as stable |
|---|---:|---:|---:|---:|
| Stable | 638,250 | 0.365 s | 45.04 cp | 24/24 |
| Tactical cache only | 448,525 | 0.264 s | 45.04 cp | 24/24 |
| Exchange ordering only | 655,856 | 0.395 s | 53.04 cp | 21/24 |
| Both, frozen match entrant | 507,912 | 0.311 s | 53.04 cp | 21/24 |

The stable trace spent 396,280 of 638,250 counted visits in quiescence (62.1%); V21 had 31,252 horizon-cache cutoffs. Cache-only consumed 29.7% fewer nodes and 27.7% less wall time in this depth workload but did not improve those 24 decisions. Combined was 14.8% faster on this workload, yet **worsened** mean move regret by 8.0 cp. The same-position median remained depth 7 for stable and V21, 12 for Stockfish. On actual game trajectories, median depths stayed 8 vs 14 at equal nodes and 11 vs 16 at equal time. Depth numbers are not directly comparable engine internals. Within these measurements, repeated tactical work is real but correcting it alone did not close the gap. [Raw same-position measurements](ablation.json) · [full counters](profile.json).

## Held-out match and verification

[All four match arms, uncertainty, PGNs and per-move telemetry](results-summary.md) · [frozen protocol](protocol.md) · [reproduction](panel-reproduce.md). Sixteen new screened openings, both colors, both builds against SF19 only, no self-play, no resignations or score adjudications. No model fitting on these **128 validation** games. All concluded legally and replayed. Bootstrapping entire opening pairs gave candidate minus stable score +1.56 percentage points (95% −3.12 to +6.25) at 16k and +3.12 (−3.12 to +9.38) at 50ms; no outright-win gain, so no confirmation gate passed. Local CPU only, no paid compute. All game engines ran without tablebases.

- 24 candidate Rust tests including UCI stop/reuse and node limits; 28 all-features tests. Default and no-default suites, strict Clippy, fmt and diff checks passed.
- Starting perft depth 5 = 4,865,609; Kiwipete depth 4 = 4,085,603. Independent 64-position generator compared 334,046 leaves. Independently generated mate-in-two suite **24/24** at 16k.
- Exchange classifier matched an exhaustive legal-recapture oracle on **2,147** seeded ordinary captures (777 losing) plus ten curated fixtures, covering king exposure, pins, slider x-rays, en passant bypass and promotions. This validates target-square material ordering, not that a sacrifice is bad chess.
- [Exact KPK opposition](zugzwang.json): on 12 nontrivial king-and-pawn positions with a WDL-preserving move imposing zugzwang, stable and V21 each preserved the theoretically best W/D/L in **12/12** at both 16k and 128k. Only the independent oracle read an external Syzygy test file; no entrant received tablebase assistance.

**Next decision:** Keep the tactical cache as a separately testable performance candidate, not a strength release; do not promote universal exchange demotion. A better next test targets quiet attacking threats and defensive move selection on a new, independent set of such positions. Prove it avoids the demonstrated mate without exploding the search tree or sacrificing sound tactics, then use a fresh external match panel. Do not tune on these 16 held-out openings and then reuse them as independent confirmation.

### Repeat the diagnostics

Build in separate target directories using locked release builds; `$BASE` is stable's binary, `$Q` has `--features v21-qhash`, `$E` has `--features v21-exchange`, `$BOTH` has `--features v21-search`, and `$SF` is the official external Stockfish 19 binary. The candidate binary SHA-256 was `49280c70d947c130d3de60cd5f2e9e672fd297daaf575ad9408e490da0aa3150`. Python tests use python-chess; choose a fresh scratch output directory. Machine speed affects times.

```sh
D=docs/v21-search
python tools/v21/diagnostics.py "$D/diagnostic-roots.json" "$OUT/ablation.json" "$BASE" "$Q" "$E" "$BOTH" "$SF"
python tools/v21/forced_mate.py --stable "$BASE" --candidate "$BOTH" --stockfish "$SF" --output "$OUT/mate.json"
python tools/v21/zugzwang.py "$KPK_TEST_DIRECTORY" "$BASE" "$BOTH" "$OUT/zugzwang.json"
# PROFILE_BASE/PROFILE_BOTH: build with v21-profile / v21-search,v21-profile
python tools/v21/profile.py "$PROFILE_BASE" "$PROFILE_BOTH" "$OUT/profile.json"
cargo test --locked --features v21-search
python tools/verify_reference.py "$BOTH" --positions 64
python tools/verify_tactics.py "$BOTH" --count 12 --nodes 16000
```
