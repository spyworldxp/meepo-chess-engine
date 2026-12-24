#!/usr/bin/env python3
"""Archive the full scale research, exact data/weight/binary hashes and WDL."""
import argparse,collections,hashlib,json,platform,statistics,zipfile
from pathlib import Path
import numpy as np
import chess,chess.pgn

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('corpus');p.add_argument('shards');p.add_argument('runs');p.add_argument('dest');a=p.parse_args()
    data=Path(a.corpus);shards=Path(a.shards);runs=Path(a.runs);out=Path(a.dest);out.mkdir(parents=True,exist_ok=True)
    dm=read(data.with_suffix('.manifest.json'));assert dm['data_sha256']==sha(data)
    manifest={'data':dm,'models':{},'matches':{},'position_audit':'whole-game split with exact canonical root/leaf FEN overlap removal; predeclared benchmark roots excluded','host_architecture':platform.machine(),'default_changed':False}
    files=[];wins=[]
    for fp in sorted(runs.glob('preflight-cpu-*.json')):
        files.append(fp);manifest.setdefault('cpu_preflight',[]).append(read(fp))
    with zipfile.ZipFile(out/'generated-data.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for f in [data,data.with_suffix('.manifest.json')]:z.write(f,f.name)
        for f in [shards/'generation.json',shards/'excluded.keys',*[shards/f'shard-{i:05d}.json'for i in range(dm['chunks'])]]:
            z.write(f,'shards/'+f.name)
    with zipfile.ZipFile(out/'generated-data.zip')as z:assert z.testzip() is None
    manifest['generated_data_zip_sha256']=sha(out/'generated-data.zip')
    for m in ('global','phase'):
        report=runs/f'{m}-report.json';rr=read(report);model=Path(f'src/scale-ranking-{m}.bin');binary=runs/f'meepo-{m}'
        assert rr['model_sha256']==sha(model) and rr['data_sha256']==sha(data)
        manifest['models'][m]={k:v for k,v in rr.items()if k!='validation_grid'}|{'binary_sha256':sha(binary)}
        files.extend([report,runs/f'{m}-report.parity.tsv'])
        for name in (f'{m}-v5-50',f'{m}-v5-100',f'{m}-sf19-50',f'{m}-sf19-100',f'{m}-v5-8000'):
            js=runs/(name+'.json');pgn=runs/(name+'.pgn');r=read(js);files.extend([js,pgn])
            assert r['candidate_sha256']==sha(binary) and r['thread_setting']==1 and r['hash_mib']==16
            assert len(r['games'])==24
            pairs=collections.defaultdict(set);paths=collections.defaultdict(list);score=collections.Counter()
            for gi,g in enumerate(r['games']):
                b=chess.Board()
                for s in g['opening'].split()+g['moves']:b.push_uci(s)
                assert b.ply()==g['plies'] and b.result(claim_draw=True)==g['result']
                pairs[g['opening']].add(g['candidate_color']);paths[g['opening']].append(g['moves']);outcome=b.outcome(claim_draw=True)
                if outcome is None:k='unfinished'
                elif outcome.winner is None:k='draws'
                elif outcome.winner==(g['candidate_color']=='white'):k='wins'
                else:k='losses'
                score[k]+=1
                if k=='wins' and 'sf19' in name:wins.append((name,gi,g['candidate_color'],b.is_checkmate()))
            assert len(pairs)==12 and all(v=={'white','black'}for v in pairs.values())
            assert all(score[k]==r[k]for k in ('wins','draws','losses','unfinished'))
            # Independent PGN parse, not just the raw record replay.
            with pgn.open() as f:
                for g in r['games']:
                    game=chess.pgn.read_game(f);assert game is not None and not game.errors and game.end().board().result(claim_draw=True)==g['result']
                assert chess.pgn.read_game(f) is None
            meta={k:v for k,v in r.items()if k!='games'}
            meta['identical_reversed_pair_move_lists']=sum(len(v)==2 and v[0]==v[1]for v in paths.values())
            before=runs/(name+'.cpu-before.txt');after=runs/(name+'.cpu-after.txt')
            if before.exists() and after.exists():
                files.extend([before,after])
                def cpu(p):return {v.split()[0]:[int(x)for x in v.split()[1:9]]for v in p.read_text().splitlines()}
                a0,a1=cpu(before),cpu(after)
                steal={}
                for key in a0.keys()&a1.keys():
                    v=[y-x for x,y in zip(a0[key],a1[key])]
                    if sum(v)>0 and v[7]>=0:steal[key]=round(v[7]*100/sum(v),3)
                meta['cpu_steal_pct']=steal
                meta['high_host_contention']=any(steal.get('cpu'+str(n),0)>20 for n in r['cpu_affinity'])
            for side in ('candidate','reference'):
                nodes=[q['nodes']for g in r['games']for q in g[side]if q['nodes'] is not None]
                if nodes:meta[side+'_median_nodes_per_move']=statistics.median(nodes)
                times=[q['response_ms']for g in r['games']for q in g[side]]
                if times:meta[side+'_median_response_ms']=statistics.median(times);meta[side+'_p95_response_ms']=float(np.percentile(times,95))
            manifest['matches'][name]=meta|dict(records_sha256=sha(js),pgn_sha256=sha(pgn),games=len(r['games']))
    manifest['scheduled_games']=sum(v['games']for v in manifest['matches'].values())
    manifest['clock_contention_flagged_matches']=[k for k,v in manifest['matches'].items()if v.get('high_host_contention')]
    manifest['decision']='No promotion. Global weak positional signal, balanced actual equal-node/time against base, 0 SF19 wins. Phase selected zero on validation.'
    with zipfile.ZipFile(out/'evidence.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for f in files:z.write(f,f.name)
    with zipfile.ZipFile(out/'evidence.zip')as z:assert z.testzip() is None
    manifest['evidence_zip_sha256']=sha(out/'evidence.zip')
    manifest['sf19_verified_wins']=[dict(match=m,game_index=i,color=c,checkmate=q)for m,i,c,q in wins]
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# Meepo v10: scaled original move preference training','',
      'This is an opt-in research branch. Default Meepo v0.2.0 is unchanged. No claim of 90% wins against Stockfish 19.','',
      f"## Corpus: {dm['retained_roots']:,} retained roots",
      f"Generated {dm['generated_roots']:,} roots across {dm['chunks']} atomic two-game shards; independently replayed {dm['candidate_paths_replayed']:,} candidate PVs. Earlier original data and raw benchmark opening FENs were excluded. No external game corpus or teacher weights copied. Exact root/leaf overlap across train/validation/test: **0**.",'',
      '| Split | Roots | Games | Candidate PVs | Deep labels | Tactical roots |','|---|---:|---:|---:|---:|---:|']
    for s,v in dm['splits'].items():lines.append(f"| {s} | {v['roots']} | {v['games']} | {v['candidates']} | {v['deep']} | {v['tactical']} |")
    lines.extend(['','## Learning results','',
      '| Model | Changed quarter-unit weights | Split | Teacher-best choice baseline → adapter | Regret cp baseline → adapter | Pair CE baseline → adapter |','|---|---:|---|---|---|---|'])
    for m,r in manifest['models'].items():
        for s in ('validation','test'):
            v=r['splits'][s];b,c=v['baseline'],v['candidate']
            lines.append(f"| {m} | {r['changed_weights']} | {s} | {b['best_fraction']:.1%} → {c['best_fraction']:.1%} | {b['teacher_regret_cp']:.2f} → {c['teacher_regret_cp']:.2f} | {b['pair_cross_entropy']:.5f} → {c['pair_cross_entropy']:.5f} |")
    lines.extend(['','Fixed-tree teacher ranking is a diagnostic, not evidence of stronger play. Exact quantized parity cases and the validation grid are in the evidence archive.','',
      '## Complete paired games','',
      'Twelve new opening pairs per row, reversed colors, one thread, 16 MiB hash. Stockfish 19 skill 20 and strength limit disabled. Equal-node games are auxiliary; at 300 plies a live game stays explicitly incomplete. Every raw game and PGN was independently replayed. Host CPU steal snapshots and per-move response times are archived; high VM contention is flagged, never silently removed based on results.','',
      '| Candidate/opponent | Budget | W | D | L | Incomplete |','|---|---|---:|---:|---:|---:|'])
    for name,r in manifest['matches'].items():
        budget=f"{r['ms_per_move']} ms/move"if r['ms_per_move']else f"{r['nodes_per_move']} nodes/move"
        lines.append(f"| {name.rsplit('-',1)[0]} | {budget} | {r['wins']} | {r['draws']} | {r['losses']} | {r['unfinished']} |")
    g50=manifest['matches']['global-sf19-50'];g100=manifest['matches']['global-sf19-100']
    p50=manifest['matches']['phase-sf19-50'];p100=manifest['matches']['phase-sf19-100']
    lines.extend(['','## Decision','',
      f"**Do not promote.** The learned global head won {g50['wins']}/{g50['games']} at 50 ms and {g100['wins']}/{g100['games']} at 100 ms against unrestricted Stockfish 19. These are separate opening/time sets, not one homogeneous match. The learned candidate also failed to demonstrate strength against frozen Meepo at equal nodes or equal clock.",
      f"The phase architecture selected zero deltas in validation. Its {p50['wins']}/{p50['games']} and {p100['wins']}/{p100['games']} SF19 wins belong to the unchanged-evaluation control, not a trained improvement. At equal nodes all {manifest['matches']['phase-v5-8000']['identical_reversed_pair_move_lists']} reversed opening pairs reproduced identical board move sequences.",
      "Host steal exceeded the predefined 20% flag in: "+(", ".join(manifest['clock_contention_flagged_matches']) or 'none')+". Originals are retained without outcome-based exclusion. A post-run CPU-load preflight remained high; repeats were not claimed. Timing-sensitive results under contention have reduced precision; the under-threshold 50ms learned SF19 screen and deterministic equal-node comparisons independently show no demonstrated improvement.",
      "A materially different next research step is training a larger original neural feature representation and optimized incremental updates, rather than more tiny frozen output adapters; this needs substantially broader independent data and rigorous engine matches."])
    lines.extend(['','All variants remain experimental. Distinct time controls and opening sets are not pooled into one strength estimate.',
      '','## Reproduce','',
      'See [pipeline and training instructions](README.md), the frozen [match script](../../tools/run_scale_research.sh), and exact input and output digests in [manifest.json](manifest.json).',
      '[Generated original positions and raw shard data](generated-data.zip) · [complete match records, PGNs, validation grid and parity](evidence.zip).',''])
    (out/'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps(dict(roots=dm['retained_roots'],games=manifest['scheduled_games'],sf19_wins=wins),indent=2))
if __name__=='__main__':main()
