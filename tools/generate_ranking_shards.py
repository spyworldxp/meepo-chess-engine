#!/usr/bin/env python3
"""Resumable, fixed-node chess preference corpus from original mixed self-play.

Each independent 12-game shard is atomically committed only on completion.
Teacher: full-strength SF19, all candidates equally cold-searched, with a
larger budget applied to the *whole root* if rank is close/disagreeing/tactical.
Whole-game splits and FEN overlap removal precede any training, never after fit.
Launch multiple disjoint --chunks ranges on different CPU sets; rerun same range
to resume. No downloaded game corpus or teacher network export.
"""
import argparse, concurrent.futures, hashlib, json, os, random, time
from pathlib import Path
import chess, chess.engine
from generate_ranking import cfg

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def key(f):
    return ' '.join(chess.Board(f).fen().split()[:4])

def write_atomic(p, obj):
    t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with open(t,'x') as f:
        json.dump(obj,f,separators=(',',':'));f.write('\n')
        f.flush();os.fsync(f.fileno())
    os.replace(t,p)

def score(info,turn):
    result=info.get('score')
    return result.pov(turn).score() if result is not None else None

def play_game(gid,args,t,m,starts,old):
    rng=random.Random(args.seed*1000003+gid);b=chess.Board();game=object()
    source=('teacher-selfplay','meepo-selfplay','mixed')[gid%3]
    split='test' if gid%10==0 else 'validation' if gid%10==1 else 'train'
    for s in starts[gid%len(starts)].split():
        b.push_uci(s)
    # Generate new plausible starting middlegames, not random hanging pieces.
    for _ in range(rng.randint(5,12)):
        top=t.analyse(b,chess.engine.Limit(nodes=2200),multipv=4,game=game)
        best=score(top[0],b.turn)
        if best is None:break
        plausible=[v['pv'][0] for v in top if v.get('pv') and score(v,b.turn) is not None and best-score(v,b.turn)<=80]
        if not plausible:break
        b.push(rng.choice(plausible))
        if b.is_game_over(claim_draw=True):break
    out=[];next_at=max(b.ply(),rng.randrange(15,22));seen=set();root_sign=b.turn
    for _ in range(115):
        if b.is_game_over(claim_draw=True) or len(out)>=args.positions_per_game:break
        player=t if source=='teacher-selfplay' or (source=='mixed' and b.turn==root_sign) else m
        trav=player.analyse(b,chess.engine.Limit(nodes=1200),game=game)
        pv=trav.get('pv',[]);v=score(trav,b.turn)
        if not pv:break
        f=b.fen();k=' '.join(f.split()[:4])
        if b.ply()>=next_at and v is not None and abs(v)<300 and len(b.piece_map())>=8 and k not in old and k not in seen:
            turn=b.turn
            nominees=t.analyse(b,chess.engine.Limit(nodes=18000),multipv=3,game=object())
            my=m.analyse(b,chess.engine.Limit(nodes=5000),game=object())
            if not my.get('pv'):
                b.push(pv[0]);next_at=b.ply()+2
                continue
            candidates=list(dict.fromkeys([q['pv'][0] for q in nominees if q.get('pv')]+[my['pv'][0]]))
            children=[]
            for mv in candidates:
                child=b.copy(stack=False);child.push(mv)
                if child.is_game_over(claim_draw=True):continue
                tt=t.analyse(child,chess.engine.Limit(nodes=args.nodes),game=object())
                sc=score(tt,turn)
                if sc is not None and abs(sc)<=1400:
                    children.append([mv,child,sc,tt.get('nodes',0)])
            if len(children)>=2:
                sorted_cp=sorted((x[2] for x in children),reverse=True)
                base_choice=my['pv'][0]
                tactical=b.is_check() or any(b.gives_check(x[0]) or b.is_capture(x[0]) for x in children)
                disagrees=max(children,key=lambda x:x[2])[0]!=base_choice
                # The held-out label is always deep. For training, increase
                # equal budgets across a root when its supervision is harder.
                deep=split!='train' or (disagrees and (tactical or sorted_cp[0]-sorted_cp[1]<65)) or sorted_cp[0]-sorted_cp[1]<25
                rows=[]
                for mv,child,first,nodes in children:
                    if deep:
                        tt=t.analyse(child,chess.engine.Limit(nodes=args.deep_nodes),game=object())
                        final=score(tt,turn);deep_n=tt.get('nodes',0)
                    else:final=first;deep_n=0
                    if final is None or abs(final)>1400:continue
                    mm=m.analyse(child,chess.engine.Limit(nodes=3500),game=object())
                    old_cp=score(mm,turn);line=mm.get('pv',[])
                    if old_cp is None or abs(old_cp)>1500 or not line:continue
                    leaf=child.copy(stack=False)
                    for move in line:leaf.push(move)
                    if leaf.is_game_over(claim_draw=True):continue
                    if key(leaf.fen()) in old:continue
                    rows.append(dict(move=mv.uci(),teacher_cp=final,initial_cp=first,baseline_cp=old_cp,leaf=leaf.fen(en_passant='fen'),leaf_root_sign=1 if leaf.turn==turn else -1,pv_len=len(line),pv=[q.uci() for q in line],leaf_in_check=leaf.is_check(),teacher_nodes=nodes,deep_nodes=deep_n))
                if len(rows)>=2 and any(c['move']==base_choice.uci() for c in rows):
                    out.append(dict(game=gid,split=split,source=source,root=b.fen(en_passant='fen'),baseline_choice=base_choice.uci(),tactical=tactical,deep=deep,candidates=rows));seen.add(k)
            next_at=b.ply()+rng.randrange(4,9)
        b.push(pv[0])
    return out

def run_worker(spec):
    args,cpu,ids,starts,old,fingerprint=spec
    os.sched_setaffinity(0,{cpu})
    with chess.engine.SimpleEngine.popen_uci(args.sf,timeout=120) as t,chess.engine.SimpleEngine.popen_uci(args.meepo,timeout=120) as m:
        cfg(t);cfg(m)
        for chunk in ids:
            path=Path(args.out)/f'shard-{chunk:05d}.json';start=time.monotonic()
            # Each shard records a configuration fingerprint. A resumed range
            # cannot silently mix engines, seed, or budgets with earlier runs.
            if path.exists():
                d=json.loads(path.read_text())
                assert d['fingerprint']==fingerprint and d['chunk']==chunk
                continue
            rows=[]
            for game in range(args.game_offset+chunk*args.shard_games,args.game_offset+(chunk+1)*args.shard_games):
                game_start=time.monotonic()
                records=play_game(game,args,t,m,starts,old)
                rows.extend(records)
                print(f'game {game} cpu {cpu}: {len(records)} roots in {time.monotonic()-game_start:.1f}s',flush=True)
            write_atomic(path,dict(fingerprint=fingerprint,chunk=chunk,games=args.shard_games,rows=rows))
            print(f'chunk {chunk} cpu {cpu}: {len(rows)} roots, {sum(len(r["candidates"])for r in rows)} candidates, {time.monotonic()-start:.1f}s',flush=True)

def gen():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('sf','meepo','openings','out'):p.add_argument(k)
    p.add_argument('--exclude',nargs='+',default=[]);p.add_argument('--resume-exclusion-cache',action='store_true',help='restore verified original synthetic FEN key checkpoint without requiring old raw files')
    p.add_argument('--chunks',required=True,help='inclusive start, exclusive end, e.g. 0:10')
    p.add_argument('--cpus',required=True);p.add_argument('--stride',type=int,default=1,help='scheduler-only chunk stride; use to recover one failed lane')
    p.add_argument('--nodes',type=int,default=24000);p.add_argument('--deep-nodes',type=int,default=48000)
    p.add_argument('--seed',type=int,default=183491)
    p.add_argument('--game-offset',type=int,default=100000);p.add_argument('--shard-games',type=int,default=12);p.add_argument('--positions-per-game',type=int,default=8)
    args=p.parse_args()
    assert args.deep_nodes>=args.nodes>0
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    meta={k:v for k,v in vars(args).items() if k not in ('chunks','cpus','stride','resume_exclusion_cache','sf','meepo','openings','out','exclude')}
    manifest=out/'generation.json';cache=out/'excluded.keys'
    if args.resume_exclusion_cache:
        # Preserve the original input names and fingerprint even if restored
        # to another location. Verify the actual binaries/book and saved FEN
        # key cache before computing any new labels.
        receipt=json.loads((out/'checkpoint-summary.json').read_text())
        saved=json.loads(manifest.read_text());prior=saved['settings']
        assert {k:v for k,v in prior.items()if k!='inputs'}==meta
        assert list(prior['inputs'].values())[:3]==[sha(p)for p in (args.sf,args.meepo,args.openings)]
        assert receipt['fingerprint']==saved['fingerprint']
        assert sha(cache)==receipt['excluded_keys_sha256']
        meta=prior
    else:
        assert args.exclude, 'fresh collection requires original exclusion inputs'
        meta['inputs']={str(i):sha(i) for i in [args.sf,args.meepo,args.openings,*args.exclude]}
    fingerprint=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    if manifest.exists():assert json.loads(manifest.read_text())['fingerprint']==fingerprint
    else:write_atomic(manifest,dict(fingerprint=fingerprint,settings=meta))
    old=set()
    if cache.exists():
        old=set(cache.read_text().splitlines())
    else:
        assert not args.resume_exclusion_cache
        for p in args.exclude:
            for line in Path(p).read_text().splitlines():
                r=json.loads(line);old.add(key(r.get('fen',r.get('root'))))
                for c in r.get('candidates',[]):old.add(key(c['leaf']))
        temp=cache.with_name(cache.name+f'.{os.getpid()}.tmp')
        temp.write_text('\n'.join(sorted(old))+'\n')
        os.replace(temp,cache)
    starts=[l for l in Path(args.openings).read_text().splitlines() if l and not l.startswith('#')]
    cs=list(map(int,args.cpus.split(',')));lo,hi=map(int,args.chunks.split(':'));assert args.stride>0;print(f'{len(old)} excluded positions, chunks {lo}:{hi}:{args.stride} on {cs}',flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(cs)) as pool:
        list(pool.map(run_worker,[(args,cpu,range(lo+i*args.stride,hi,len(cs)*args.stride),starts,old,fingerprint)for i,cpu in enumerate(cs)]))

if __name__=='__main__':gen()
