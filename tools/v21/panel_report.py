#!/usr/bin/env python3
"""Render the frozen V21 match summaries after legal replay and paired comparison."""
import json,sys
from pathlib import Path
def report(d):
    def load(n):return json.loads((d/n).read_text())
    r=load('results-paired.json');modes={'nodes':'16,000 nodes/move','time':'50 ms/move'};lines=['# V21: paired game results vs Stockfish 19','', 'All four arms played the same 16 fresh opening positions, once per color. Every game was against the actual unrestricted Stockfish 19; no engine played another Meepo build. The 128 legally replayed games are validation, not training.','','| Per-move budget | Meepo build | W / D / L | Outright wins | Score (½ per draw) | Median reported depth, Meepo / SF | Median wall ms, Meepo / SF |','|---|---|---:|---:|---:|---:|---:|']
    for mode,title in modes.items():
        for tag in ['stable','candidate']:
            s=load(f'{tag}-{mode}-summary.json');a=s['samples']['meepo'];b=s['samples']['stockfish']
            lines.append(f"| {title} | {tag} | {s['wins']} / {s['draws']} / {s['losses']} | {s['outright_win_pct']:.2f}% | {s['score_pct']:.2f}% | {a['median_last_uci_depth']:g} / {b['median_last_uci_depth']:g} | {a['response_ms_median']:.1f} / {b['response_ms_median']:.1f} |")
    lines+=['','**Paired evidence.** Compared with stable on identical openings and colors:']
    for mode,title in modes.items():
        m=r['modes'][mode];s=m['scores'];w=m['outright_wins'];lo,hi=s['opening_cluster_bootstrap_95_percentile_pp'];lines.append(f"- **{title}:** {s['delta_percentage_points']:+.2f} percentage points in score (illustrative 95% paired-opening bootstrap {lo:+.2f} to {hi:+.2f}). {s['more_by_opening']} opening pairs favored V21, {s['fewer_by_opening']} favored stable, and {s['same_by_opening']} tied. Outright win-rate difference {w['delta_percentage_points']:+.2f} points.")
    lines+=['',f"Match side of the [preregistered gate](protocol.md): **{'passed' if r['match_side_of_expansion_gate'] else 'not passed'}**. The pilot itself never promotes stable. The 90% outright-win target was **{'met on these samples only' if r['target_90pct_outright_attained_in_both'] else 'not met'}**. A small panel, especially with few wins, is not an Elo estimate; a zero-width bootstrap for an unobserved type of outcome is not proof it is impossible.",'','## Verification','', '- SF19 1 thread, skill 20, strength limiting off, no tablebases. Same 16 MiB hash and resource request per move for both engines in each game, cold hash between games; no opening selection by Meepo. Each timed matched pair used the exact same physical core, with alternating build order. Outcomes replayed independently from PGN using legal game rules, including claimable draws; no adjudication or invented timeout draws.','- Engine-reported depths and last-iteration node counters are not directly comparable across engines. Timed wall response includes operating-system and protocol overhead. See per-move records and percentiles in each summary; a 50ms budget is not a clock-forfeit rule.','- [Preregistered opening book](openings.json) · [Paired comparison incl. transitions](results-paired.json) · [Reproduction commands](panel-reproduce.md).','']
    for mode,title in modes.items():
        lines += [f'**{title}**: '+' · '.join(f'[{tag} PGN]({tag}-{mode}-pgn.gz) / [telemetry]({tag}-{mode}-telemetry.json.gz) / [summary, hashes]({tag}-{mode}-summary.json)' for tag in ['stable','candidate']),'']
    (d/'results-summary.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report(Path(sys.argv[1]))
