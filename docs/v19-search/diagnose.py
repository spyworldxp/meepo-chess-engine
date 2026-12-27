#!/usr/bin/env python3
"""Replay every candidate move in the three recorded V18 timed losses.
Teacher searches start from independent empty hash and preserve game history.
Confirm up to two early/high-regret nonterminal examples per loss at 256k nodes.
The 64k scan and confirmed cases are development evidence, not a holdout."""
import argparse, concurrent.futures, gzip, json, os, statistics
from pathlib import Path
import chess
import chess.engine

def score(e,b,n,roots=None):
    a=e.analyse(b,chess.engine.Limit(nodes=n),game=object(),root_moves=roots)
    return dict(cp=a['score'].pov(b.turn).score(mate_score=10000),move=a['pv'][0].uci(),
                depth=a['depth'],nodes=a.get('nodes'))

def configure(e):
    e.configure({k:v for k,v in [('Threads',1),('Hash',16),('Move Overhead',0),('Skill Level',20),('UCI_LimitStrength',False)] if k in e.options})

def scan(arg):
    i,g,teacher,binaries,cpu = arg
    os.sched_setaffinity(0,{cpu})
    b=chess.Board()
    for m in g['opening'].split():b.push_uci(m)
    side=g['candidate_color']=='white'
    events=[]; own=0; positions={}
    with chess.engine.SimpleEngine.popen_uci(teacher) as e:
        configure(e)
        for mv in g['moves']:
            m=chess.Move.from_uci(mv)
            if b.turn==side:
                stats=g['candidate'][own]; own+=1
                best=score(e,b,64000)
                played=best if best['move']==mv else score(e,b,64000,[m])
                item=dict(ply=b.ply(),fullmove=b.fullmove_number,fen=b.fen(),move=mv,
                          san=b.san(m),quiet=not(b.is_capture(m) or m.promotion),
                          best=best,played=played,regret=best['cp']-played['cp'],match_stats=stats)
                events.append(item);positions[b.ply()]=b.copy()
            b.push(m)
        assert b.result(claim_draw=True)==g['result']
        # Select first major drop and largest serious regret before evaluation
        # was already substantially adverse. In a game with no such candidate
        # take the largest regret among the first 20 moves instead.
        relevant=[x for x in events if -180<=x['best']['cp']<=800]
        choice=[]
        early=next((x for x in relevant if x['regret']>=120),None)
        if early:choice.append(early)
        largest=max(relevant or events[:20],key=lambda x:x['regret'])
        if not choice or largest['ply']!=choice[0]['ply']:choice.append(largest)
        confirmed=[]
        for x in choice:
            p=positions[x['ply']]
            best=score(e,p,256000)
            played=best if best['move']==x['move'] else score(e,p,256000,[chess.Move.from_uci(x['move'])])
            confirmed.append(dict(ply=x['ply'],fen=x['fen'],move=x['move'],san=x['san'],quiet=x['quiet'],
                                  history=[m.uci() for m in p.move_stack],best=best,played=played,
                                  regret=best['cp']-played['cp'],comparison={}))
        for binary,name in zip(binaries,['stable','v18']):
            with chess.engine.SimpleEngine.popen_uci(binary) as eng:
                configure(eng)
                for x in confirmed:
                    p=positions[x['ply']]
                    out={}
                    for n in [32000,128000]:
                        res=score(eng,p,n)
                        ref=x['best']
                        judged=ref if res['move']==ref['move'] else score(e,p,256000,[chess.Move.from_uci(res['move'])])
                        out[str(n)]=dict(**res,teacher_cp=judged['cp'],regret=max(0,ref['cp']-judged['cp']))
                    x['comparison'][name]=out
    stats={}
    for name in ['candidate','reference']:
        group=g[name]
        stats[name]={k:statistics.median(x[k] for x in group) for k in ['depth','nodes','response_ms']}
    print(f"loss {i}: {len(events)} candidates analysed; confirmed {[(x['san'],x['regret']) for x in confirmed]}",flush=True)
    return dict(index=i,opening=g['opening'],color=g['candidate_color'],result=g['result'],
                game_plies=g['plies'],medians=stats,moves=events,confirmed=confirmed)

def main():
    p=argparse.ArgumentParser()
    for k in ['input','teacher','stable','v18','output']:p.add_argument(k)
    a=p.parse_args()
    data=json.load(gzip.open(a.input))
    cases=[(i,g,a.teacher,[a.stable,a.v18],12+j) for j,(i,g) in enumerate((i,g) for i,g in enumerate(data['games']) if g['candidate_score']==0)]
    assert len(cases)==3
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(scan,cases))
    with open(a.output,'x') as f:json.dump(dict(scan_nodes=64000,confirm_nodes=256000,losses=result),f,indent=2)
if __name__=='__main__':main()
