"""Generate the report only once all three complete, independently audited arms exist."""
import argparse,collections,json
from pathlib import Path
import chess.pgn
def load(p):return json.loads(p.read_text())
def annotate(p):
    out={}
    with p.open()as f:
        while (g:=chess.pgn.read_game(f)) is not None:
            assert not g.errors
            stm=g.headers['White']=='Meepo-stage6';res=g.headers['Result']
            val=.5 if res=='1/2-1/2'else float((res=='1-0')==stm)
            k=(g.board().epd(),stm);assert k not in out;out[k]=val
    assert len(out)==200
    return out
def compare(a,b):
    assert a.keys()==b.keys()
    return dict(better=sum(a[k]>b[k]for k in a),equal=sum(a[k]==b[k] for k in a),worse=sum(a[k]<b[k]for k in a),net_points=sum(a.values())-sum(b.values()))
def run(w,out):
    ag=load(w/'aggregation.json');ct=load(w/'common-test.json')['metrics']; arms={k:load(w/('arena-'+k)/'replay.json')for k in ('classical','sf-only','ensemble')}
    gs={k:annotate(w/('arena-'+k)/'games.pgn') for k in arms}
    comparisons={k:compare(gs['ensemble'],gs[k])for k in ('classical','sf-only')};(out/'artifacts'/'paired-arm-comparison.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    testinfo={}
    for k in ('stage6-default','v24-stockfish-only','v24-ensemble'):
        path=w/('stage6-default-test.log'if k=='stage6-default'else k+'-tests.log')
        import re
        s=path.read_text()
        values=list(map(int,re.findall(r'test result: ok. (\d+) passed',s)))
        assert sum(values)==112 and 'test result: FAILED'not in s
        testinfo[k]=sum(values)
    n=sum(x['rows']for x in ag['profile'].values());agree=sum(x['majority_size'].get('5',0)for x in ag['profile'].values())
    rows=['# V24 five-engine teacher pilot: verified outcomes','',
          'Five genuine UCI teachers supplied independent supervision for one original Meepo NNUE. A matched Stockfish-only fine-tune and the unchanged classical Stage 6 binary are controls. The 90% outright target was **not met**. No promotion, no change to stable main, no Elo claim and no requested-node setting described as tournament strength.','',
          '## Full Stockfish 19 matches (new, color-paired)','',
          '|Meepo evaluation|Wins|Draws|Losses|Outright wins|Score|Legally replayed plies|','|---|---:|---:|---:|---:|---:|---:|']
    for k,v in arms.items():
        rows.append(f"|{k}|{v['W']}|{v['D']}|{v['L']}|{v['outright_win_pct']:.1f}%|{v['score_pct']:.2f}%|{v['plies']:,}|")
    rows+=['','600 completed games: exactly 200 per variant. **Same 100 independently locked fresh openings, both colors against full Stockfish 19**, one thread and 16 MiB per side, 4,096 requested nodes per move, roomy safety clock. All outcomes replayed from PGN. No time forfeits or illegal moves. These games did not feed either training checkpoint. [Audit, PGNs and actual engine nodes](artifacts/arena).','']
    for k,v in arms.items():
        warnings=(w/('arena-'+k)/'match.log').read_text().count('No info line available to extract score')
        rows.append(f"- {k}: {v['endings']}; median annotated depths Meepo {v['reported_depth']['Meepo-stage6']['median']}, Stockfish {v['reported_depth']['Stockfish19']['median']}; observed max annotated nodes {v['node_stats']['Meepo-stage6']['max']}/{v['node_stats']['Stockfish19']['max']}. Fastchess logged {warnings} missing-score annotations; moves and outcomes were replayed, missing evaluations were not fabricated.")
    rows+=['','Compare the **same opening and same Meepo color**, not a Meepo-vs-Meepo trial:']
    for k,c in comparisons.items():rows.append(f"- Ensemble versus {k}: {c['better']} better game outcomes, {c['equal']} equal, {c['worse']} worse; net {c['net_points']:+.1f} points across 200.")
    rows+=['','## What really trained','',f"- {n:,} five-way complete positions: "+', '.join(f"{v['rows']:,} {k}"for k,v in ag['profile'].items())+'. 95 roots without matching exact teacher scores dropped from **both** arms, never filled.',f"- Teacher outputs: "+'; '.join(f"{k} {v['rows']:,}"for k,v in ag['teacher_inputs'].items())+'. All cp relative to the mover, mate signals stored separately. Only '+f'{agree:,}/{n:,} positions had all five teachers vote for the same move.',"- Each original student used **372 optimizer updates** on the owner's RTX 5080, 12 epochs, same initial weights and row order; no third-party model weights entered Meepo. Zero overlap found between the new rows or arena roots and 251,798 underlying warm-start training feature positions. The old public games' identities are not recoverable for a stronger cross-corpus opening provenance guarantee.",'','### Frozen test positions (251; same targets for every model)','',
    '|Model|Five-teacher proxy MAE ↓|SF proxy MAE ↓|Actual outcome Brier ↓|Vote move beats 1 alternative ↑|','|---|---:|---:|---:|---:|']
    for k,v in ct.items():rows.append(f"|{k}|{v['five_teacher_proxy_mae']:.5f}|{v['stockfish_proxy_mae']:.5f}|{v['real_game_outcome_brier']:.5f}|{100*v['vote_top_vs_random']:.2f}%|")
    rows+=['','Both fine-tunes improve static predictions over the frozen initial network, but the five-teacher model does not beat its Stockfish-only control on these common static metrics. Beating one sampled alternative is **not** top-1 move accuracy. Neither static accuracy nor this point result establishes an Elo improvement.','',
    '## Verification and limitations','','- All 112 Rust release tests passed for each of: default, Stockfish-only, ensemble. Four Python protocol tests passed. Independent compiled Rust/standalone integer decoder: 858/858 positions per fitted network, plus all 251 actual held-out CUDA-to-integer forward results per arm. Each compiled binary passed all 40 fastchess UCI compliance checks.',
    '- Fresh-arena roots come from reproducible legal random openings screened for approximate balance, not a representative human or tournament book. Small, SF-dominated source data and limited search budgets are important limitations. No wall-clock or SPRT strength trial in this pilot. Policy values are teacher preferences, not tablebase truth; four tree-search teachers are correlated and Leela uses incomparable MCTS visit units.',
    '- Recommended next controlled experiment: on teacher disagreements, spend more search on competing root moves and label their *margin*, then test the single-teacher and ensemble alternatives on the same untouched positions before paying for another match panel. Avoid promoting the current ensemble on a static metric or loss-count difference.','',
    '[Reproduce the data, training and matches](README.md) · [Teacher provenance](artifacts/teachers) · [Common test metrics](artifacts/common-test.json) · [Arena audits](artifacts/arena).','']
    (out/'RESULTS.md').write_text('\n'.join(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.work,a.out)
