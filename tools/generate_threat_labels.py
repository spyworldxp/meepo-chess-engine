#!/usr/bin/env python3
"""Generate original SF19-labelled self-play positions, including tactical positions.
No external games, parameters or source code. CPU-affined, fixed-node UCI searches.
Outputs JSONL with game-grouped train/holdout. Do not use benchmark openings."""
import argparse, concurrent.futures, hashlib,json,os,random
from pathlib import Path
import chess, chess.engine

def shard(arg):
    engine,seeds,ids,budget,seed,cpu=arg; os.sched_setaffinity(0,{cpu}); rows=[]
    with chess.engine.SimpleEngine.popen_uci(engine) as e:
        e.configure({"Threads":1,"Hash":16,"Skill Level":20,"UCI_LimitStrength":False})
        for gid in ids:
            rng=random.Random(seed*100003+gid);b=chess.Board();game=object()
            for m in seeds[gid%len(seeds)].split():b.push_uci(m)
            for _ in range(rng.randint(2,7)):
                options=[m for m in b.legal_moves if not b.is_capture(m) and not b.gives_check(m)]
                if options:b.push(rng.choice(options))
            for turn in range(88):
                if b.is_game_over(claim_draw=True):break
                info=e.analyse(b,chess.engine.Limit(nodes=budget),game=game); pv=info.get('pv',[])
                if not pv:break
                m=pv[0]; assert m in b.legal_moves
                cp=info['score'].white().score()
                if cp is not None and abs(cp)<=1200 and b.ply()>=10:
                    rows.append(dict(game=gid,split='holdout' if gid%5==0 else 'train',fen=b.fen(en_passant='fen'),white_cp=cp,tactical=b.is_check() or b.is_capture(m) or b.gives_check(m) or bool(m.promotion)))
                if rng.random()<.085:
                    opts=list(b.legal_moves)
                    if opts:m=rng.choice(opts)
                b.push(m)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('engine');p.add_argument('out');p.add_argument('--games',type=int,default=164);p.add_argument('--nodes',type=int,default=3000);p.add_argument('--seed',type=int,default=7881);p.add_argument('--cpus',default='6,7,8');p.add_argument('--openings',default='tools/openings-smoke.txt');a=p.parse_args()
    cs=[int(c) for c in a.cpus.split(',')];seeds=[s for s in Path(a.openings).read_text().splitlines() if s and not s.startswith('#')]
    args=[(a.engine,seeds,range(i,a.games,len(cs)),a.nodes,a.seed,c) for i,c in enumerate(cs)]
    if Path(a.out).exists():raise FileExistsError(a.out)
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(cs)) as pool: rows=sorted(sum(list(pool.map(shard,args)),[]),key=lambda x:x['game'])
    with open(a.out,'x') as f:
        for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
    print(json.dumps(dict(count=len(rows),tactical=sum(r['tactical'] for r in rows),engine_sha256=hashlib.sha256(Path(a.engine).read_bytes()).hexdigest(),seed=a.seed,nodes=a.nodes,games=a.games)))
