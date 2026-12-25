#!/usr/bin/env python3
"""Paired-color, single-worker-per-lane UCI matches; no evaluation adjudication."""
import argparse, concurrent.futures, gzip, hashlib, json, os, pathlib, statistics, time
import chess, chess.engine, chess.pgn

def digest(p):
 return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def cpu_snapshot(cpu):
 with open('/proc/stat') as f:
  values=next(line.split()[1:] for line in f if line.startswith(f'cpu{cpu} '))
 return {'cpu_jiffies':list(map(int,values)),'load_average':list(os.getloadavg())}
def games(t):
 cand,ref,cm,rm,ms,nodes,cpu,pairs=t
 os.sched_setaffinity(0,{cpu})
 start=cpu_snapshot(cpu); records=[]
 limit=chess.engine.Limit(time=ms/1000) if ms else chess.engine.Limit(nodes=nodes)
 baseenv={k:v for k,v in os.environ.items() if k!='MEEPO_NNUE_MODEL'}
 ca_env=baseenv|({'MEEPO_NNUE_MODEL':cm} if cm else {})
 re_env=baseenv|({'MEEPO_NNUE_MODEL':rm} if rm else {})
 with chess.engine.SimpleEngine.popen_uci(cand,timeout=60,env=ca_env) as a,chess.engine.SimpleEngine.popen_uci(ref,timeout=60,env=re_env) as b:
  for e in [a,b]:
   opts={k:v for k,v in [('Threads',1),('Hash',16),('Move Overhead',0),('Skill Level',20),('UCI_LimitStrength',False)] if k in e.options}
   e.configure(opts)
  ids=[a.id,b.id]
  for idx,opening in pairs:
   for candidate_color in [True,False]:
    for e in [a,b]:
     if 'Clear Hash' in e.options:e.configure({'Clear Hash':None})
    board=chess.Board()
    for m in opening.split():board.push_uci(m)
    record={'pair':idx,'opening':opening,'candidate_color':'white' if candidate_color else 'black','opening_fen':board.fen(en_passant='legal'),'moves':[],'telemetry':[],'cpu':cpu}
    game=object();begin=time.monotonic()
    while board.ply()<300 and not board.is_game_over(claim_draw=True):
     is_candidate=board.turn==candidate_color
     e=a if is_candidate else b
     stamp=time.perf_counter_ns()
     answer=e.play(board,limit,game=game,info=chess.engine.INFO_BASIC|chess.engine.INFO_SCORE)
     ms_used=(time.perf_counter_ns()-stamp)/1e6
     if answer.move not in board.legal_moves:raise RuntimeError(f'Illegal move at {board.fen()}')
     record['moves'].append(answer.move.uci())
     score=answer.info.get('score')
     record['telemetry'].append({'side':'candidate' if is_candidate else 'reference','depth':answer.info.get('depth'),'nodes':answer.info.get('nodes'),'engine_time_ms': None if answer.info.get('time') is None else answer.info['time']*1000,'wall_ms':ms_used,'score_cp':score.relative.score(mate_score=30000) if score else None})
     board.push(answer.move)
    outcome=board.outcome(claim_draw=True)
    record.update(result=board.result(claim_draw=True),winning_color=None if outcome is None or outcome.winner is None else ('white' if outcome.winner else 'black'),termination=outcome.termination.name if outcome else 'PLY_LIMIT_UNFINISHED',candidate_score=None if outcome is None else (0.5 if outcome.winner is None else int(outcome.winner==candidate_color)),plies=board.ply(),elapsed_s=time.monotonic()-begin)
    records.append(record)
    print(f"pair {idx}, candidate {record['candidate_color']}, {record['result']}, {record['termination']}, {record['plies']} ply",flush=True)
 return {'cpu':cpu,'start':start,'end':cpu_snapshot(cpu),'identities':ids,'games':records}
def replay(records,filename,ids):
 with open(filename,'x',encoding='utf8') as fp:
  for rec in records:
   b=chess.Board()
   for m in rec['opening'].split()+rec['moves']:b.push_uci(m)
   out=b.outcome(claim_draw=True)
   assert b.ply()==rec['plies'] and b.result(claim_draw=True)==rec['result']
   assert (out.termination.name if out else 'PLY_LIMIT_UNFINISHED')==rec['termination']
   assert rec['candidate_score']==(None if out is None else 0.5 if out.winner is None else int(out.winner==(rec['candidate_color']=='white')))
   g=chess.pgn.Game.from_board(b)
   g.headers.update({'Event':'Meepo V17 paired research','Site':'Local synthetic match','Date':time.strftime('%Y.%m.%d'),'Round':f"{rec['pair']}.{1 if rec['candidate_color']=='white' else 2}",'White':ids[0] if rec['candidate_color']=='white' else ids[1],'Black':ids[1] if rec['candidate_color']=='white' else ids[0],'Result':rec['result'],'Termination':rec['termination']})
   print(g,file=fp,end='\n\n')
 # Independent parse/replay of exported PGN, not only the raw move list.
 with open(filename,encoding='utf8') as fp:
  for rec in records:
   g=chess.pgn.read_game(fp);assert g and not g.errors
   board=g.end().board();assert board.ply()==rec['plies'] and board.result(claim_draw=True)==rec['result']
  assert chess.pgn.read_game(fp) is None

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for x in ['candidate','reference','openings','output']:p.add_argument(x,type=pathlib.Path)
 p.add_argument('--candidate-name',default='candidate');p.add_argument('--reference-name',default='reference')
 p.add_argument('--candidate-model',type=pathlib.Path);p.add_argument('--reference-model',type=pathlib.Path);p.add_argument('--pairs',type=int,choices=[4,8],required=True)
 budget=p.add_mutually_exclusive_group(required=True);budget.add_argument('--ms',type=int);budget.add_argument('--nodes',type=int)
 p.add_argument('--cpus',default='18,19');a=p.parse_args()
 cpus=list(map(int,a.cpus.split(',')));assert 1<=len(cpus)<=2 and len(set(cpus))==len(cpus) and set(cpus)<=os.sched_getaffinity(0)
 assert (a.ms or a.nodes)>0
 starts=[s.strip() for s in a.openings.read_text().splitlines() if s.strip() and not s.startswith('#')]
 assert len(starts)==a.pairs and len(set(starts))==a.pairs
 for model in [a.candidate_model,a.reference_model]:
  if model is not None:assert model.is_file()
 targets=[a.output.with_suffix(s) for s in ['.json.gz','.pgn','.summary.json']]
 assert not any(x.exists() for x in targets),'Use a fresh match prefix.'
 begin=time.monotonic()
 args=[(str(a.candidate.resolve()),str(a.reference.resolve()),str(a.candidate_model.resolve())if a.candidate_model else None,str(a.reference_model.resolve())if a.reference_model else None,a.ms,a.nodes,cpu,list(enumerate(starts,1))[i::len(cpus)]) for i,cpu in enumerate(cpus)]
 with concurrent.futures.ProcessPoolExecutor(max_workers=len(args)) as pool:
  parts=list(pool.map(games,args))
 records=sorted([g for p in parts for g in p['games']],key=lambda g:(g['pair'],g['candidate_color']!='white'))
 assert len(records)==2*a.pairs and all({r['candidate_color'] for r in records if r['pair']==i}=={'white','black'} for i in range(1,a.pairs+1))
 outcomes=[r['candidate_score'] for r in records]
 wins=outcomes.count(1);draws=outcomes.count(.5);losses=outcomes.count(0);unfinished=outcomes.count(None)
 pairs=[ [r['candidate_score'] for r in records if r['pair']==i] for i in range(1,a.pairs+1)]
 pair_scores=[sum(v) for v in pairs if None not in v]
 summary={'candidate_name':a.candidate_name,'reference_name':a.reference_name,'candidate_sha256':digest(a.candidate),'reference_sha256':digest(a.reference),'candidate_model_sha256':digest(a.candidate_model)if a.candidate_model else None,'reference_model_sha256':digest(a.reference_model)if a.reference_model else None,'book_sha256':digest(a.openings),'candidate_uci':parts[0]['identities'][0],'reference_uci':parts[0]['identities'][1],'ms':a.ms,'nodes':a.nodes,'thread_count':1,'hash_mib':16,'max_plies':300,'wins':wins,'draws':draws,'losses':losses,'unfinished':unfinished,'outright_win_fraction_all':wins/len(records),'score_fraction_completed':(wins+.5*draws)/(wins+draws+losses) if wins+draws+losses else None,'pair_won_tied_lost':[sum(v>1 for v in pair_scores),sum(v==1 for v in pair_scores),sum(v<1 for v in pair_scores)],'incomplete_pairs':len(pairs)-len(pair_scores),'elapsed_seconds':time.monotonic()-begin,'date_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'lanes':[{k:v for k,v in part.items() if k!='games'} for part in parts]}
 for side in ['candidate','reference']:
  samples=[t for g in records for t in g['telemetry'] if t['side']==side]
  summary[side+'_medians']={k:statistics.median(v) if (v:=[t[k] for t in samples if t[k] is not None]) else None for k in ['depth','nodes','engine_time_ms','wall_ms']}
 replay(records,targets[1],[a.candidate_name,a.reference_name])
 with open(targets[0],'xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as gz:gz.write(json.dumps({'summary':summary,'games':records},separators=(',',':')).encode())
 targets[2].write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
