#!/usr/bin/env python3
"""Original deterministic mixed/self-play with cold deeper CP/WDL labels.
Streaming JSONL game groups, atomic completed shards and reproducible manifests.
No downloaded games or network copying. Explicitly label unfinished games null.
"""
import argparse,concurrent.futures,hashlib,json,os,random,socket,time
from pathlib import Path
import chess,chess.engine
from .common import digest,hash_json,read_json,write_json_atomic,split_for,SCHEMA

def configure(e,teacher=False):
 opts={'Threads':1,'Hash':32,'Skill Level':20,'UCI_LimitStrength':False,'Move Overhead':0}
 if teacher:opts['UCI_ShowWDL']=True
 e.configure({k:v for k,v in opts.items()if k in e.options})
def label(info,turn):
 sc=info.get('score');cp=sc.pov(turn).score()if sc is not None else None
 w=info.get('wdl');wdl=None
 if w is not None:
  z=w.pov(turn);wdl=[int(z.wins),int(z.draws),int(z.losses)]
 return cp,wdl,int(info.get('nodes',0)),int(info.get('depth',0))
def analyze(e,b,n,**kwargs):return e.analyse(b,chess.engine.Limit(nodes=n),game=object(),**kwargs)
def plausible(e,b,n=2200,multi=4,gap=80):
 opts=analyze(e,b,n,multipv=multi)
 if not opts:return []
 first=label(opts[0],b.turn)[0]
 return [x['pv'][0]for x in opts if x.get('pv') and first is not None and label(x,b.turn)[0]is not None and first-label(x,b.turn)[0]<=gap]
def play(gid,a,t,m,starts,origin):
 rng=random.Random(a.seed*1000003+gid);b=chess.Board();game=object();source=('teacher-selfplay','learner-selfplay','mixed')[gid%3]
 ident=f'{origin}:{gid}';split=split_for(gid);records=[];sides=[]
 for mv in starts[gid%len(starts)].split():b.push_uci(mv)
 for _ in range(rng.randint(3,8)):
  if b.is_game_over(claim_draw=True):break
  opts=plausible(t,b,n=a.opening_nodes)
  if not opts:break
  b.push(rng.choice(opts))
 mixed_color=bool(gid%2);next_at=max(a.min_ply,b.ply())
 samples=0
 while b.ply()<a.max_plies and not b.is_game_over(claim_draw=True):
  player=t if source=='teacher-selfplay' or (source=='mixed'and b.turn==mixed_color)else m
  trav=player.analyse(b,chess.engine.Limit(nodes=a.play_nodes),game=game)
  pv=trav.get('pv',[])
  if not pv:break
  coarse=label(trav,b.turn)[0]
  if b.ply()>=next_at and samples<a.positions_per_game and coarse is not None and abs(coarse)<a.max_cp and len(b.piece_map())>=5:
   turn=b.turn;move=pv[0];tactical=b.is_check()or b.is_capture(move)or b.gives_check(move)
   first=analyze(t,b,a.nodes);cp,wdl,n,depth=label(first,turn)
   if cp is not None and n>=a.nodes*.95 and abs(cp)<=a.max_cp:
    deep=split!='train' or tactical or abs(cp)<100
    if deep:
     tt=analyze(t,b,a.deep_nodes);c,w,n2,d2=label(tt,turn)
     if c is not None and n2>=a.deep_nodes*.95 and abs(c)<=a.max_cp:cp,wdl,n,depth=c,w,n2,d2
     else:cp=None
    if cp is not None:
     rec=dict(kind='static',source='original-generated',game=ident,gid=gid,split=split,mode=source,fen=b.fen(en_passant='fen'),cp=cp,wdl=wdl,nodes=n,depth=depth,tactical=tactical,outcome=None)
     records.append(rec);sides.append(turn);samples+=1
     if a.ranking_every>0 and samples%a.ranking_every==0:
      top=analyze(t,b,a.nomination_nodes,multipv=3)
      my=analyze(m,b,a.leaf_nodes)
      cand=list(dict.fromkeys([x['pv'][0]for x in top if x.get('pv')]+([my['pv'][0]]if my.get('pv')else [])))
      cs=[]
      for cm in cand:
       child=b.copy(stack=False);child.push(cm)
       if child.is_game_over(claim_draw=True):continue
       teacher=analyze(t,child,a.deep_nodes);tc,tw,tn,td=label(teacher,turn)
       own=analyze(m,child,a.leaf_nodes);line=own.get('pv',[])
       if tc is None or abs(tc)>a.max_cp or tn<a.deep_nodes*.95 or not line:continue
       leaf=child.copy(stack=False)
       for lm in line:
        assert lm in leaf.legal_moves;leaf.push(lm)
       if leaf.is_game_over(claim_draw=True):continue
       cs.append(dict(move=cm.uci(),fen=leaf.fen(en_passant='fen'),pv=[lm.uci()for lm in line],sign=1 if leaf.turn==turn else -1,teacher_cp=tc,teacher_wdl=tw,nodes=tn,depth=td))
      if len(cs)>=2:
       records.append(dict(kind='ranking',source='original-generated',game=ident,gid=gid,split=split,mode=source,root=b.fen(en_passant='fen'),candidates=cs,outcome=None));sides.append(turn)
   next_at=b.ply()+a.stride
  b.push(pv[0])
 # Real final board outcome only; a capped game is not a fabricated draw.
 outcome=b.outcome(claim_draw=True)
 if outcome is not None:
  for rec,side in zip(records,sides):
   if rec['kind']=='static':rec['outcome']=.5 if outcome.winner is None else float(outcome.winner==side)
 return records,b.result(claim_draw=True)

def run_worker(spec):
 a,chunks,cpu,settings,fp,starts=spec
 if cpu is not None and hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{cpu})
 root=Path(a.out)
 with chess.engine.SimpleEngine.popen_uci(a.teacher,timeout=240)as t,chess.engine.SimpleEngine.popen_uci(a.learner,timeout=240)as m:
  configure(t,True);configure(m)
  for chunk in chunks:
   data=root/f'raw-{chunk:07d}.jsonl';manifest=data.with_suffix('.manifest.json');lock=data.with_suffix('.lock')
   if manifest.exists():
    j=read_json(manifest);assert j['fingerprint']==fp and j['sha256']==digest(data)and j['chunk']==chunk;continue
   if lock.exists()and a.break_stale_lock:
    os.replace(lock,lock.with_name(lock.name+f'.abandoned-{time.time_ns()}'))
   try:
    with lock.open('x',encoding='utf-8')as f:f.write(json.dumps(dict(host=socket.gethostname(),pid=os.getpid())))
   except FileExistsError:raise RuntimeError(f'{lock.name} exists: use disjoint shards or explicit --break-stale-lock after confirming owner stopped')
   try:
    if data.exists():os.replace(data,data.with_name(data.name+f'.orphan-{time.time_ns()}'))
    tmp=data.with_name(data.name+f'.{os.getpid()}.tmp')
    counts={'train':0,'validation':0,'test':0};kind={'static':0,'ranking':0};games={}
    st=time.monotonic()
    with tmp.open('x',encoding='utf-8')as f:
     for gid in range(a.game_offset+chunk*a.games_per_shard,a.game_offset+(chunk+1)*a.games_per_shard):
      rows,result=play(gid,a,t,m,starts,fp[:20]);games[str(gid)]=result
      for rec in rows:
       f.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n');counts[rec['split']]+=1;kind[rec['kind']]+=1
     f.flush();os.fsync(f.fileno())
    os.replace(tmp,data)
    j=dict(schema=SCHEMA,source='original-generated',license='Original synthetic chess positions and computed numeric labels; no external game corpus',chunk=chunk,fingerprint=fp,settings=settings,teacher_name=t.id.get('name'),learner_name=m.id.get('name'),file=data.name,sha256=digest(data),bytes=data.stat().st_size,counts=counts,kinds=kind,games=games)
    write_json_atomic(manifest,j)
    print(f'completed {chunk}: {kind} in {time.monotonic()-st:.2f}s',flush=True)
   finally:
    lock.unlink(missing_ok=True)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('teacher');p.add_argument('learner');p.add_argument('openings');p.add_argument('out')
 p.add_argument('--shards',required=True,help='half-open integer range START:END');p.add_argument('--workers',type=int,default=1);p.add_argument('--cpus',default='')
 p.add_argument('--games-per-shard',type=int,default=32);p.add_argument('--game-offset',type=int,default=0);p.add_argument('--seed',type=int,default=189101)
 p.add_argument('--nodes',type=int,default=50000);p.add_argument('--deep-nodes',type=int,default=150000)
 p.add_argument('--nomination-nodes',type=int,default=30000);p.add_argument('--leaf-nodes',type=int,default=8000);p.add_argument('--play-nodes',type=int,default=3000);p.add_argument('--opening-nodes',type=int,default=3000)
 p.add_argument('--positions-per-game',type=int,default=32);p.add_argument('--max-plies',type=int,default=220);p.add_argument('--min-ply',type=int,default=12);p.add_argument('--stride',type=int,default=4);p.add_argument('--ranking-every',type=int,default=4);p.add_argument('--max-cp',type=int,default=1600)
 p.add_argument('--break-stale-lock',action='store_true');a=p.parse_args()
 lo,hi=map(int,a.shards.split(':'));assert 0<=lo<hi and a.workers>0 and a.games_per_shard>0 and 0<a.nodes<=a.deep_nodes and a.stride>0 and a.ranking_every>=0 and a.game_offset>=0
 root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
 settings={k:v for k,v in vars(a).items()if k not in ('teacher','learner','openings','out','shards','workers','cpus','break_stale_lock')}
 settings['inputs']={k:digest(getattr(a,k))for k in ('teacher','learner','openings')};settings['schema']=SCHEMA
 fp=hash_json(settings)
 gp=root/'generation.json';meta=dict(settings=settings,fingerprint=fp)
 if gp.exists():
  if read_json(gp)!=meta:raise RuntimeError('generation parameters differ; choose a new output or restore exact manifest')
 else:
  # A crash during this one-time manifest creation is explicit, never silently
  # accepted. Start a single coordinator first for a shared directory.
  with gp.open('x',encoding='utf-8')as f:json.dump(meta,f,indent=2,sort_keys=True);f.write('\n')
 starts=[s.strip()for s in Path(a.openings).read_text().splitlines()if s.strip() and not s.startswith('#')];assert starts
 cpus=list(map(int,a.cpus.split(',')))if a.cpus else [None]*a.workers
 assert len(cpus)==a.workers and (a.cpus==''or len(set(cpus))==len(cpus))
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers)as pool:list(pool.map(run_worker,[(a,range(lo+i,hi,a.workers),cpus[i],settings,fp,starts)for i in range(a.workers)]))
if __name__=='__main__':main()
