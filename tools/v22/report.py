"""Regenerate the release decision and optional proof telemetry summary from evidence."""
from pathlib import Path
import sys,json,gzip
from statistics import median
d=Path(sys.argv[1])
def read(f):return json.loads((d/f).read_text())
def write(f,v):(d/f).write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
p=read('results-paired.json');diagnostic=read('diagnostics-results.json')
labels={'nodes':'16,000 nodes','time':'50 ms'}; totals={tag:[0,0,0] for tag in ('stable','candidate')};summaries={};extras={}
for mode in labels:
    for tag in totals:
        a=read(f'{tag}-{mode}-summary.json');summaries[(tag,mode)]=a
        for j,k in enumerate(('wins','draws','losses')):totals[tag][j]+=a[k]
    records=json.loads(gzip.decompress((d/f'candidate-{mode}-telemetry.json.gz').read_bytes()))
    moves=[v for g in records for v in g if v['meepo']]
    visits=sum(v['threat_visits'] for v in moves);total=sum(v['actual_total_nodes'] for v in moves)
    for v in moves:assert v['threat_visits']<=v['actual_total_nodes'] and v['threat_vetoes']<=v['threat_proofs']
    extras[mode]=dict(candidate_moves=len(moves),moves_with_probe=sum(v['threat_visits']>0 for v in moves),
       moves_with_proof=sum(v['threat_proofs']>0 for v in moves),moves_with_enforced_veto=sum(v['threat_vetoes']>0 for v in moves),
       total_proofs=sum(v['threat_proofs'] for v in moves),enforced_vetoes=sum(v['threat_vetoes'] for v in moves),
       proof_nodes=visits,total_candidate_nodes=total,proof_node_pct=round(100*visits/total,4),
       maximum_reported_actual_total_nodes=max(v['actual_total_nodes'] for v in moves),
       games_with_enforced_veto=sum(any(v['meepo'] and v['threat_vetoes'] for v in g) for g in records))
write('proof-usage.json',extras)
w,dr,l=totals['candidate'];wb,db,lb=totals['stable'];n=w+dr+l
lines=['# Meepo V22: threat-aware defense', '',
       f'**Decision: research only.** V22 finished **{w} wins, {dr} draws, {l} losses** in {n} games against unrestricted Stockfish 19. Stable scored **{wb} wins, {db} draws, {lb} losses** on the same openings, colors and resource settings. The redesign fixes a demonstrated forced mate and an independent quiet-defense error, but did not establish better match strength. Outright win rate was **{100*w/n:g}%**, not the target of 90%. Main remains on `1113e0d`. No fitted model or self-play was involved.',
       '', '## What changed', '',
       'Meepo still uses its native Rust alpha-beta search and unchanged bundled Akimbo evaluation. Instead of treating every plausible quiet move as safe when normal search runs out of depth, it challenges selected proposed root moves with a separate legal short-mate proof. A quiet attacking idea can start the proof; **every legal defense must fail** before Meepo rejects the move. Only then does normal search choose another real move. Unproved is not safe. Both searches share the same time, node and cancellation limits. [Design and limits](design.md) · [Rust proof](../../src/threat.rs) · [root integration](../../src/search.rs).',
       '', '## Chess evidence', '',
       '- **Known loss, 16k nodes:** stable selected **22...Ra7?**; after **23.g6!** all 33 legal replies lose to mate in three or less. V22 selected **22...c4**, which independent exhaustive enumeration confirms avoids that short mate. Stockfish chose **22...Bxg5**. Escaping this mate is not proof of a draw or best play. [All legal branches](known-root.json).',
       '- **Fresh quiet defense:** from `8/5k2/n2p4/3N4/8/8/2q5/K7 w - - 0 1`, stable played **Nb6**, allowing a forced mate in two. V22 played **Nb4**; Stockfish picked **Ne3**. Those are the only two moves that escape this short mate. On the frozen 40-position set, this was the only 16k change from stable: quiet defense **7/8 → 8/8**, quiet attack **6/6**, checking tactics **6/6**, KPK **8/8**, and 12-position mean SF-relative regret **11.58 cp** unchanged. At 50 ms both got all eight defenses. One changed decision is not an Elo claim. [Frozen positions](diagnostics-roots.json) · [per-position answers and timing](diagnostics-results.json).',
       '- **Fixed depth:** four-position depth-11 workload took median 0.275 seconds for stable and 0.276 for V22 at identical 638,250 visited nodes. This mostly unchallenged workload alone does not measure cost on dangerous boards. All six preregistered diagnostic gates passed; that authorized full external games, not promotion.',
       '', '## External validation', '',
       f'{p["total_legally_replayed_games"]} completed and legally replayed games: {n} V22 vs SF19 and {n} stable vs SF19. No build played another Meepo. The same 25 new opening roots were played from both colors at each resource setting; one thread, 16 MiB hash, full-strength SF skill 20 with limiting off, no tablebases and no adjudications. Draw claims follow python-chess. These are validation games, not training data or a calibrated rating.',
       '', '| Budget per move | Build | W / D / L | Outright wins | Half-point score | Median reported depth, Meepo / SF |',
       '|---|---|---:|---:|---:|---:|']
for mode,label in labels.items():
    for tag in ('stable','candidate'):
        a=summaries[(tag,mode)];s=a['samples'];lines.append(f"| {label} | {tag} | {a['wins']} / {a['draws']} / {a['losses']} | {a['outright_win_pct']:.1f}% | {a['score_pct']:.1f}% | {s['meepo']['median_last_uci_depth']:g} / {s['stockfish']['median_last_uci_depth']:g} |")
lines+=['','Matched half-point score difference (V22 minus stable), resampling whole opening pairs:']
for mode,label in labels.items():
    q=p['modes'][mode]['scores'];lo,hi=q['opening_cluster_bootstrap_95_percentile_pp']
    lines.append(f"- **{label}:** {q['delta_percentage_points']:+.1f} percentage points (illustrative paired 95% interval {lo:+.1f} to {hi:+.1f}); {q['more_by_opening']} openings favored V22, {q['fewer_by_opening']} stable, {q['same_by_opening']} tied.")
lines+=['','**What the proof stage actually did in games:**']
for mode,label in labels.items():
    a=extras[mode];lines.append(f"- **{label}:** examined {a['moves_with_probe']:,} of {a['candidate_moves']:,} candidate turns, enforced at least one veto on {a['moves_with_enforced_veto']} turns across {a['games_with_enforced_veto']} games. Proofs used {a['proof_node_pct']:.3f}% of actual candidate nodes; equal-node percentages are not CPU percentages.")
lines+=['','## Decision and next experiment','',
       'Keep the legal threat verifier on this research branch; do not promote it as a stronger playing release. A short-mate veto can correct genuine tactical errors without repairing the ordinary choices that led into bad positions. A separate retrospective screen across four fixed-node losses found no single move crossing from ≥−150 to ≤−300 cp under the retrospective 32k-node teacher test. At the first move whose child was evaluated at −300 cp or worse, the starting estimates were already **−245 to −279 cp**; V22 made **zero threat probes** on each of those four turns. This suggests investigating earlier non-mating decisions, not reflexively increasing the king-threat budget. Four examples do not explain the whole match. [All screened moves and limits](loss-samples.json).',
       '', 'Before further training, locate early non-mating mistakes by examining the change in the difference between Meepo’s move and alternative quiet defenses along full games, rather than demanding one dramatic threshold crossing. Use deeper independent child evaluations and fresh game-level holdouts. A follow-on search design should spend extra work on at most a few competing defenses in *recoverable* positions; keep exact short-mate handling as a separate safety mechanism. Do not reuse this panel to claim a successful tuned follow-up.',
       '', '## Verification and reproduction','',
       '- Locked Rust tests: **27 default, 30 all features, 24 no-default**. Strict Clippy, formatting and Git whitespace checks passed. Includes proof interruption/rollback, history isolation, actual versus enforced vetoes, mate/stalemate and claim handling. Reference perft: start depth 5 = **4,865,609**, Kiwipete depth 4 = **4,085,603**; 64 independent legal positions matched **334,046** leaves; generated mate-in-two **24/24**.',
       '- Source freeze [8a683d3](https://github.com/spyworldxp/meepo-chess-engine/commit/8a683d327dfc03c66e5884489da932b304cc236e). Candidate release SHA-256 `09435a6b56da944f156e137aab5782505233ce09a0fd05c9cb3f909520eed3a0`. All evidence from local CPU; no GPU training, paid compute, or tuning on these validation games.',
       '- [Preregistered match rules](protocol.md) · [frozen diagnostics](diagnostics-protocol.md) · [certificate audit](diagnostics-audit.json) · [frozen openings](openings.json) · [paired results](results-paired.json) · [proof-node telemetry totals](proof-usage.json) · [reproduction and commands](reproduce.md).',
       '']
for mode,label in labels.items():
    lines.append(f'**{label}**: '+' · '.join(f'[{tag} PGNs]({tag}-{mode}-pgn.gz) / [per-move telemetry]({tag}-{mode}-telemetry.json.gz) / [summary]({tag}-{mode}-summary.json)' for tag in totals))
(d/'README.md').write_text('\n'.join(lines)+'\n')
