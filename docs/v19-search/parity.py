#!/usr/bin/env python3
"""Compare node-limited UCI search result parity and interleaved wall time."""
import argparse, json, math, statistics, time
import chess
import chess.engine

def board_for(moves):
    b=chess.Board()
    for m in moves:b.push_uci(m)
    return b

def main():
    p=argparse.ArgumentParser()
    for k in ['v18','v19','openings','losses','out']:p.add_argument(k)
    a=p.parse_args()
    from pathlib import Path
    roots=[(f'confirm-{i+1:02d}',l.split()) for i,l in enumerate(x for x in Path(a.openings).read_text().splitlines() if x.strip() and not x.startswith('#'))]
    for loss in json.loads(Path(a.losses).read_text())['losses']:
        for c in loss['confirmed']:roots.append((f'loss-{loss["index"]}-{c["ply"]}',c['history']))
    assert len(roots)==12
    report=[]
    with chess.engine.SimpleEngine.popen_uci(a.v18) as old, chess.engine.SimpleEngine.popen_uci(a.v19) as new:
        for e in (old,new):e.configure({k:v for k,v in [('Hash',16),('Threads',1),('Move Overhead',0)] if k in e.options})
        for i,(name,moves) in enumerate(roots):
            b=board_for(moves); record=dict(name=name,moves=moves,budgets={})
            for n,reps in [(32000,1),(128000,3)]:
                results={'v18':[],'v19':[]}
                for rep in range(reps):
                    order=[('v18',old),('v19',new)]
                    if (i+rep)%2:order.reverse()
                    for tag,eng in order:
                        t=time.monotonic()
                        info=eng.analyse(b,chess.engine.Limit(nodes=n),game=object())
                        elapsed=1000*(time.monotonic()-t)
                        sc=info['score'].pov(b.turn)
                        pv=[m.uci() for m in info['pv']]
                        move=info.get('pv',[None])[0];assert move in b.legal_moves
                        results[tag].append(dict(pv=pv,score=str(sc),depth=info['depth'],nodes=info['nodes'],
                                                 wall_ms=elapsed,uci_time_ms=1000*info['time']))
                match_keys=['pv','score','depth','nodes']
                truth={k:results['v18'][0][k] for k in match_keys}
                parity=all({k:r[k] for k in match_keys}==truth for values in results.values() for r in values)
                medians={tag:statistics.median(x['wall_ms'] for x in v) for tag,v in results.items()}
                record['budgets'][str(n)]=dict(parity=parity,results=results,median_ms=medians,ratio=medians['v18']/medians['v19'])
            report.append(record)
            print(name,record['budgets']['128000']['parity'],round(record['budgets']['128000']['ratio'],4),flush=True)
    complete=all(b['parity'] for r in report for b in r['budgets'].values())
    ratio=math.exp(statistics.mean(math.log(r['budgets']['128000']['ratio']) for r in report))
    with open(a.out,'x') as f:json.dump(dict(parity=complete,geomean_speed_ratio=ratio,positions=report),f,indent=2)
    print(f'parity={complete}, geometric mean speed ratio={ratio:.6f}',flush=True)
    if not complete:raise SystemExit('fixed-node parity mismatch')

if __name__=='__main__':main()
