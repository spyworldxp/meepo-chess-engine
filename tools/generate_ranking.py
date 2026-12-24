#!/usr/bin/env python3
"""Create fresh disjoint candidate-move preferences, not static FEN labels.
One fixed full-strength Stockfish process and one frozen Meepo per CPU. Each
candidate is separately evaluated with a cold hash and identical node budget.
Feature extraction later uses the frozen Meepo PV leaf, not teacher weights."""
import argparse, concurrent.futures,hashlib,json,os,random
from pathlib import Path
import chess,chess.engine

def cfg(e):
    opts={k:v for k,v in [('Threads',1),('Hash',16),('Skill Level',20),('UCI_LimitStrength',False)] if k in e.options}
    e.configure(opts)
def key(f):return ' '.join(f.split()[:4])
def worker(spec):
    sf,meepo,starts,gids,seed,cpu,pergame,old,teacher_n,root_n,leaf_n,balanced=spec
    os.sched_setaffinity(0,{cpu});res=[]
    with chess.engine.SimpleEngine.popen_uci(sf,timeout=120) as t,chess.engine.SimpleEngine.popen_uci(meepo,timeout=120) as m:
        cfg(t);cfg(m)
        for gid in gids:
            rng=random.Random(seed*1000003+gid);b=chess.Board();game=object()
            for s in starts[gid%len(starts)].split():b.push_uci(s)
            for _ in range(rng.randint(3,8)):
                qs=[a for a in b.legal_moves if not b.is_capture(a) and not b.gives_check(a)]
                if balanced:
                    opts=t.analyse(b,chess.engine.Limit(nodes=1800),multipv=4,game=game)
                    best=opts[0]['score'].pov(b.turn).score(mate_score=10000)
                    plausible=[v['pv'][0] for v in opts if v.get('pv') and best-v['score'].pov(b.turn).score(mate_score=10000)<=80]
                    if plausible:b.push(rng.choice(plausible))
                elif qs:b.push(rng.choice(qs))
            count=0;next_at=rng.randrange(12,19)
            for _ in range(100):
                if b.is_game_over(claim_draw=True) or count==pergame:break
                trav=t.analyse(b,chess.engine.Limit(nodes=900),game=game)
                score=trav['score'].pov(b.turn).score();pv=trav.get('pv',[])
                if not pv:break
                if b.ply()>=next_at and score is not None and abs(score)<220 and not b.is_check() and len(b.piece_map())>=9 and key(b.fen()) not in old:
                    root=b.turn;top=t.analyse(b,chess.engine.Limit(nodes=root_n),multipv=3,game=object())
                    my=m.analyse(b,chess.engine.Limit(nodes=leaf_n*2),game=object())
                    cand=list(dict.fromkeys([q['pv'][0] for q in top if q.get('pv')]+[my['pv'][0]]))
                    rows=[]
                    for mv in cand:
                        child=b.copy(stack=False);child.push(mv)
                        if child.is_game_over(claim_draw=True):continue
                        # Equal cost per candidate from child state, no root priority or TT bias.
                        tt=t.analyse(child,chess.engine.Limit(nodes=teacher_n),game=object())
                        mm=m.analyse(child,chess.engine.Limit(nodes=leaf_n),game=object())
                        teach=tt['score'].pov(root).score();old_score=mm['score'].pov(root).score()
                        if teach is None or old_score is None or max(abs(teach),abs(old_score))>1500:continue
                        leaf=child.copy(stack=False)
                        for lm in mm.get('pv',[]):
                            assert lm in leaf.legal_moves;leaf.push(lm)
                        if leaf.is_game_over(claim_draw=True):continue
                        rows.append(dict(move=mv.uci(),teacher_cp=teach,baseline_cp=old_score,leaf=leaf.fen(en_passant='fen'),leaf_root_sign=1 if leaf.turn==root else -1,pv_len=len(mm.get('pv',[])),pv=[lm.uci() for lm in mm.get('pv',[])],leaf_in_check=leaf.is_check()))
                        if not balanced:rows[-1].pop('pv')  # original pilot schema
                    if len(rows)>=2:
                        res.append(dict(game=gid,split='test' if gid%10==0 else 'validation' if gid%10==1 else 'train',root=b.fen(en_passant='fen'),baseline_choice=my['pv'][0].uci(),candidates=rows));count+=1
                    next_at=b.ply()+rng.randrange(5,10)
                move=pv[0]
                if rng.random()<(.025 if balanced else .12):
                    qs=[a for a in b.legal_moves if not b.is_capture(a) and not b.gives_check(a)]
                    if balanced:
                        alt=t.analyse(b,chess.engine.Limit(nodes=1600),multipv=3,game=game)
                        best=alt[0]['score'].pov(b.turn).score(mate_score=10000)
                        opts=[v['pv'][0] for v in alt if v.get('pv') and best-v['score'].pov(b.turn).score(mate_score=10000)<=75]
                        if opts:move=rng.choice(opts)
                    elif qs:move=rng.choice(qs)
                b.push(move)
    return res
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('sf');p.add_argument('meepo');p.add_argument('openings');p.add_argument('out');p.add_argument('--exclude',nargs='+',required=True);p.add_argument('--games',type=int,default=180);p.add_argument('--balanced',action='store_true');p.add_argument('--game-offset',type=int,default=0);p.add_argument('--positions-per-game',type=int,default=6);p.add_argument('--teacher-nodes',type=int,default=20000);p.add_argument('--root-nodes',type=int,default=20000);p.add_argument('--leaf-nodes',type=int,default=2200);p.add_argument('--seed',type=int,default=91731);p.add_argument('--cpus',default='6,7,8');a=p.parse_args()
 if Path(a.out).exists():raise FileExistsError(a.out)
 olds={key(json.loads(s)['fen'])for f in a.exclude for s in Path(f).read_text().splitlines()}
 starts=[s for s in Path(a.openings).read_text().splitlines()if s and not s.startswith('#')];cs=list(map(int,a.cpus.split(',')));tasks=[(a.sf,a.meepo,starts,range(a.game_offset+i,a.game_offset+a.games,len(cs)),a.seed,c,a.positions_per_game,olds,a.teacher_nodes,a.root_nodes,a.leaf_nodes,a.balanced) for i,c in enumerate(cs)]
 with concurrent.futures.ProcessPoolExecutor(max_workers=len(cs))as pool:rows=sorted(sum(pool.map(worker,tasks),[]),key=lambda r:r['game'])
 seen=set();by={};valid=[]
 for r in rows:
  k=key(r['root'])
  if k in seen:continue
  seen.add(k);valid.append(r);by[r['split']]=by.get(r['split'],0)+1
 with open(a.out,'x')as f:
  for r in valid:f.write(json.dumps(r,separators=(',',':'))+'\n')
 meta=dict(roots=len(valid),splits=by,candidates=sum(len(r['candidates']) for r in valid),excluded_positions=len(olds),games=a.games,seed=a.seed,balanced=a.balanced,game_offset=a.game_offset,teacher_nodes_per_child=a.teacher_nodes,nomination_nodes=a.root_nodes,meepo_leaf_nodes=a.leaf_nodes,sha256={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in (a.sf,a.meepo,a.openings,a.out)})
 Path(a.out+'.manifest.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta))
