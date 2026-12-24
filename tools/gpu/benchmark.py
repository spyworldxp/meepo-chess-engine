#!/usr/bin/env python3
"""Portable UCI paired-match harness for exported independent model files.
Both engines same nodes or movetime, reversed colors; never adjudicate live games.
"""
import argparse,collections,concurrent.futures,json,os,time
from pathlib import Path
import chess,chess.engine,chess.pgn
from .common import digest,write_json_atomic

def cpu_snapshot():
 try:return {l.split()[0]:[int(x)for x in l.split()[1:9]]for l in Path('/proc/stat').read_text().splitlines()if l.startswith('cpu')and l.split()[0].startswith('cpu')}
 except (OSError,ValueError):return {}
def configure(e):
 settings={'Threads':1,'Hash':16,'Move Overhead':0,'Skill Level':20,'UCI_LimitStrength':False}
 e.configure({k:v for k,v in settings.items()if k in e.options})
def worker(spec):
 a,items,cpu=spec
 if cpu is not None:os.sched_setaffinity(0,{cpu})
 ce=os.environ|{'MEEPO_NNUE_MODEL':str(Path(a.model).resolve())};re=os.environ.copy()
 if a.reference_model:re['MEEPO_NNUE_MODEL']=str(Path(a.reference_model).resolve())
 else:re.pop('MEEPO_NNUE_MODEL',None)
 budget=chess.engine.Limit(nodes=a.nodes,time=None if a.ms is None else a.ms/1000)
 rows=[]
 with chess.engine.SimpleEngine.popen_uci(a.candidate,env=ce,timeout=120)as engine,chess.engine.SimpleEngine.popen_uci(a.reference,env=re,timeout=120)as opponent:
  configure(engine);configure(opponent)
  ids=dict(candidate=engine.id.get('name'),reference=opponent.id.get('name'))
  for opening in items:
   for side in (chess.WHITE,chess.BLACK):
    b=chess.Board();game=object();played=[];stats=[[],[]]
    for mv in opening.split():b.push_uci(mv)
    while b.ply()<a.max_plies and not b.is_game_over(claim_draw=True):
     cand=b.turn==side;t=time.monotonic();q=(engine if cand else opponent).play(b,budget,game=game,info=chess.engine.INFO_BASIC)
     if q.move is None or q.move not in b.legal_moves:raise RuntimeError('Illegal/absent UCI move')
     stats[not cand].append(dict(nodes=q.info.get('nodes'),depth=q.info.get('depth'),response_ms=1000*(time.monotonic()-t)))
     played.append(q.move.uci());b.push(q.move)
    o=b.outcome(claim_draw=True)
    rows.append(dict(opening=opening,candidate_color='white'if side else'black',result=b.result(claim_draw=True),termination=o.termination.name if o else 'UNFINISHED_PLY_CAP',moves=played,plies=b.ply(),candidate=stats[0],reference=stats[1],cpu=cpu))
    print(f'{cpu} {rows[-1]["candidate_color"]} {rows[-1]["result"]} {b.ply()} plies',flush=True)
 return rows,ids
def replay(rows,out):
 count=collections.Counter()
 with Path(out).open('x',encoding='utf-8')as f:
  for i,g in enumerate(rows):
   game=chess.pgn.Game();b=chess.Board();node=game
   game.headers.update(Event='Meepo GPU-backbone controlled pair',Round=str(i+1),White='Candidate'if g['candidate_color']=='white'else 'Reference',Black='Reference'if g['candidate_color']=='white'else'Candidate',Result=g['result'],Termination=g['termination'])
   for s in g['opening'].split()+g['moves']:
    move=b.parse_uci(s);b.push(move);node=node.add_variation(move)
   assert b.result(claim_draw=True)==g['result']and b.ply()==g['plies']
   o=b.outcome(claim_draw=True)
   k='unfinished'if o is None else 'draws'if o.winner is None else ('wins'if o.winner==(g['candidate_color']=='white')else'losses');count[k]+=1
   print(game,file=f,end='\n\n')
 return {k:count[k]for k in ('wins','draws','losses','unfinished')}
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for n in ('candidate','model','reference','openings','output'):p.add_argument(n)
 p.add_argument('--reference-model');p.add_argument('--pgn',required=True);p.add_argument('--workers',type=int,default=1);p.add_argument('--cpus',default='')
 g=p.add_mutually_exclusive_group(required=True);g.add_argument('--nodes',type=int);g.add_argument('--ms',type=int)
 p.add_argument('--max-plies',type=int,default=300);a=p.parse_args();assert a.workers>0 and (a.nodes or a.ms)>0 and a.max_plies>0
 if Path(a.output).exists()or Path(a.pgn).exists():raise FileExistsError('use fresh report and PGN')
 books=[s.strip()for s in Path(a.openings).read_text().splitlines()if s.strip()and not s.startswith('#')];assert books and len(books)==len(set(books))
 if a.cpus and not hasattr(os,'sched_setaffinity'):raise ValueError('CPU affinity unavailable on this OS; omit --cpus, use --workers 1')
 cpus=list(map(int,a.cpus.split(',')))if a.cpus else [None]*a.workers
 assert len(cpus)==a.workers and (not a.cpus or len(set(cpus))==len(cpus))
 before=cpu_snapshot()
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers)as pool:parts=list(pool.map(worker,[(a,books[i::a.workers],cpu)for i,cpu in enumerate(cpus)if books[i::a.workers]]))
 after=cpu_snapshot();steal={}
 for k in before.keys()&after.keys():
  v=[y-x for x,y in zip(before[k],after[k])]
  if sum(v)>0 and v[7]>=0:steal[k]=round(v[7]*100/sum(v),3)
 rows=sorted([g for part,_ in parts for g in part],key=lambda r:(books.index(r['opening']),r['candidate_color']!='white'))
 assert len(rows)==2*len(books)
 wdl=replay(rows,a.pgn)
 report=dict(candidate_sha256=digest(a.candidate),model_sha256=digest(a.model),reference_sha256=digest(a.reference),reference_model_sha256=digest(a.reference_model)if a.reference_model else None,engine_ids=parts[0][1],openings_sha256=digest(a.openings),nodes_per_move=a.nodes,ms_per_move=a.ms,max_plies=a.max_plies,threads=1,hash_mib=16,workers=a.workers,cpus=cpus,cpu_steal_pct=steal,high_host_contention=any(steal.get('cpu'+str(c),0)>20 for c in cpus if c is not None),games=rows,**wdl)
 write_json_atomic(a.output,report);print(wdl)
if __name__=='__main__':main()
