#!/usr/bin/env python3
"""Independent fixed-node post-mortem, all losses in two predefined series.
No training, no gameplay, group-disjoint diagnostic/holdout by opening pair.
"""
import argparse, collections, gzip, hashlib, json, os, pathlib, time
import chess, chess.engine, chess.pgn

p=argparse.ArgumentParser()
p.add_argument('kit',type=pathlib.Path); p.add_argument('output',type=pathlib.Path)
p.add_argument('--coarse-nodes',type=int,default=24000); p.add_argument('--confirm-nodes',type=int,default=180000)
p.add_argument('--max-candidate-moves',type=int,default=35)
a=p.parse_args(); kit=a.kit; out=a.output; coarse=a.coarse_nodes; confirm=a.confirm_nodes
sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
sf=kit/'stockfish/stockfish-linux-x86-64-universal'
assert sha(sf)=='0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19'
specs=[
 ('stable-100ms',kit/'engine-src/docs/matches-v5/v5-release-sf-100.json.gz',kit/'engine-src/docs/matches-v5/v5-release-sf-100.pgn'),
 ('v15-50ms',kit/'scale-run/sf19-50ms.json',kit/'scale-run/sf19-50ms.pgn'),
]
def records(path):
 return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())
def pgn_records(path):
 result=[]
 with path.open() as f:
  while (g:=chess.pgn.read_game(f)) is not None:
   assert not g.errors
   result.append((tuple(m.uci() for m in g.mainline_moves()),g.headers['Result']))
 return collections.Counter(result)
def replay(g):
 b=chess.Board()
 for txt in g['opening'].split()+g['moves']:
  m=chess.Move.from_uci(txt)
  assert b.is_legal(m)
  b.push(m)
 return b
def digest(g): return hashlib.sha256(g['opening'].encode()).hexdigest()
def is_loss(g):
 return g['result']==('0-1' if g['candidate_color']=='white' else '1-0')
# Stable groups are split via opening-hash, not outcome or engine evaluation.
corpora=[]; meta={}
for name,path,pgn in specs:
 d=records(path); assert d['reference_sha256']==sha(sf)
 games=d['games']
 assert collections.Counter((tuple(g['opening'].split()+g['moves']),g['result']) for g in games)==pgn_records(pgn)
 for g in games:
  b=replay(g); assert b.outcome(claim_draw=True) and b.outcome(claim_draw=True).result()==g['result']
 groups=sorted(set(digest(g) for g in games)); reserve=set(groups[:max(1,len(groups)//3)])
 chosen=[(i,g,'holdout' if digest(g) in reserve else 'development') for i,g in enumerate(games,1) if is_loss(g)]
 assert len(chosen)==d['losses']
 meta[name]={'source':str(path),'source_sha256':sha(path),'pgn':str(pgn),'pgn_sha256':sha(pgn),'candidate_sha256':d['candidate_sha256'],
             'total_games':len(games),'losses':len(chosen),'opening_groups':len(groups),'heldout_groups':len(reserve),'selected_rule':'all candidate losses, deterministic opening-hash reserve'}
 corpora.append((name,chosen))
# Development first, holdout after; all fixed-node, one Stockfish child.
all_events=[]; t0=time.monotonic(); count=0; analysis_count=0; total_nodes=0
material={chess.PAWN:100,chess.KNIGHT:320,chess.BISHOP:330,chess.ROOK:500,chess.QUEEN:900,chess.KING:0}
def material_balance(b,side):
 return sum(v*(len(b.pieces(k,side))-len(b.pieces(k,not side))) for k,v in material.items())
def phase(b):
 nonpawn=sum(v*len(b.pieces(k,side)) for k,v in material.items() if k not in (chess.PAWN,chess.KING) for side in (chess.WHITE,chess.BLACK))
 return 'endgame' if nonpawn<=2000 else 'middlegame/opening'
def pv_record(b,line,side):
 before=material_balance(b,side); q=b.copy(stack=False); san=[]; uci=[]; checks=0; captures=0; diffs=[]
 for m in line[:12]:
  assert q.is_legal(m), (q.fen(),m.uci())
  san.append(q.san(m)); uci.append(m.uci()); checks+=q.gives_check(m); captures+=q.is_capture(m); q.push(m)
  diffs.append(material_balance(q,side)-before)
 return {'uci':uci,'san':san,'checks':checks,'captures':captures,'material_delta_after_short_pv':(diffs[-1] if diffs else 0),'material_delta_after_6_plies':diffs[min(5,len(diffs)-1)] if diffs else 0}
with chess.engine.SimpleEngine.popen_uci(str(sf),timeout=30) as engine:
 assert 'Stockfish 19' in engine.id.get('name',''),engine.id
 engine.configure({'Threads':1,'Hash':16,'Skill Level':20,'UCI_LimitStrength':False})
 def analyse(b,nodes,only=None):
  global analysis_count,total_nodes
  if 'Clear Hash' in engine.options: engine.configure({'Clear Hash':None})
  info=engine.analyse(b,chess.engine.Limit(nodes=nodes),root_moves=([only] if only is not None else None))
  analysis_count+=1; total_nodes+=info.get('nodes',nodes)
  pv=info['pv']; assert pv and (only is None or pv[0]==only)
  pov=info['score'].pov(b.turn)
  cp=pov.score(mate_score=10000); assert cp is not None
  return {'cp':cp,'mate':pov.mate(),'depth':info.get('depth'),'nodes':info.get('nodes'),'pv':pv_record(b,pv,b.turn)}
 def compare(b,m,nodes):
  best=analyse(b,nodes)
  played=best if best['pv']['uci'][0]==m.uci() else analyse(b,nodes,m)
  return best,played
 def confirmed(best,played):
  return best['cp']>=-180 and played['cp']<=-180 and best['cp']-played['cp']>=120
 def event(b,m,root_game_uci,ci,telemetry,best,played,coarse_best,coarse_played):
  delta=best['cp']-played['cp']
  material_loss=played['pv']['material_delta_after_6_plies']
  tactical=played['mate'] is not None or material_loss<=-250 or played['pv']['checks']>=2 or (b.is_capture(m) and material_loss<=-100)
  return {'fen':b.fen(),'game_moves_before':root_game_uci,'ply':b.ply()+1,'fullmove':b.fullmove_number,'candidate_move_number_after_opening':ci,
          'played':m.uci(),'played_san':b.san(m),'best':best['pv']['uci'][0],'best_san':best['pv']['san'][0],
          'best_cp':best['cp'],'played_cp':played['cp'],'regret_cp':delta,'historical_telemetry':telemetry,
          'phase':phase(b),'in_check':b.is_check(),'played_is_capture':b.is_capture(m),'played_gives_check':b.gives_check(m),
          'classification':('mate/tactical' if tactical else ('endgame/nonforcing' if phase(b)=='endgame' else 'nonforcing/positional-or-horizon')),
          'best_analysis':best,'played_analysis':played,'coarse_best_cp':coarse_best['cp'],'coarse_played_cp':coarse_played['cp']}
 def process(name,gidx,g,split):
  side=g['candidate_color']=='white'; b=chess.Board(); history=g['opening'].split()
  for m in history: b.push_uci(m)
  ci=0; rows=[]; found=None; attempts=0; telemetry=g['candidate']
  for mv in g['moves']:
   m=chess.Move.from_uci(mv); assert b.is_legal(m)
   if b.turn==side:
    ci+=1; assert ci<=len(telemetry)
    if ci>a.max_candidate_moves: break
    if b.legal_moves.count()>1:
     best,played=compare(b,m,coarse)
     delta=best['cp']-played['cp']
     row={'move':ci,'fullmove':b.fullmove_number,'fen':b.fen(),'played':mv,'best':best['pv']['uci'][0],'best_cp':best['cp'],'played_cp':played['cp'],'regret_cp':delta,'best_depth':best['depth'],'played_depth':played['depth']}
     rows.append(row)
     # Broader coarse screen; exact confirmation uses preregistered accepted limits.
     if best['cp']>=-235 and played['cp']<=-130 and delta>=80:
      attempts+=1
      eb,ep=compare(b,m,confirm)
      row['confirm_best_cp']=eb['cp']; row['confirm_played_cp']=ep['cp']
      if confirmed(eb,ep):
       found=event(b,m,list(history),ci,telemetry[ci-1],eb,ep,best,played)
       assert found['played']!=found['best']
       break
   b.push(m); history.append(mv)
  return {'source':name,'source_game_index':gidx,'opening_id':digest(g),'opening':g['opening'],'candidate_color':g['candidate_color'],'result':g['result'],'split':split,
          'scanned_candidate_moves':min(ci,a.max_candidate_moves),'coarse_positions':len(rows),'confirmed_attempts':attempts,
          'first_confirmed_decisive_mistake':found,'initial_best_cp':rows[0]['best_cp'] if rows else None,'last_best_cp':rows[-1]['best_cp'] if rows else None,'trajectory':rows}
 for split in ['development','holdout']:
  for name,chosen in corpora:
   for idx,g,s in chosen:
    if s!=split: continue
    e=process(name,idx,g,s); all_events.append(e); count+=1
    # No holdout root/move values in progress messages.
    f=e['first_confirmed_decisive_mistake']; status=('decisive' if f else 'no confirmed decisive move')
    print(f'{count}/47 {name} #{idx} {split} {status} ({time.monotonic()-t0:.1f}s)',flush=True)
    with (out/'progress.jsonl').open('a') as fp: fp.write(json.dumps(e)+'\n')
  (out/f'{split}.json').write_text(json.dumps([x for x in all_events if x['split']==split],indent=2)+'\n')
 summary={'teacher':engine.id,'teacher_sha256':sha(sf),'threads':1,'hash_mib':16,'coarse_nodes':coarse,'confirm_nodes':confirm,
          'candidate_side_score_thresholds':{'best_cp_at_least':-180,'played_cp_at_most':-180,'regret_cp_at_least':120},
          'coarse_screen':{'best_cp_at_least':-235,'played_cp_at_most':-130,'regret_cp_at_least':80},'max_candidate_moves':a.max_candidate_moves,
          'sources':meta,'total_game_losses':len(all_events),'teacher_calls':analysis_count,'teacher_total_nodes':total_nodes,'elapsed_seconds':time.monotonic()-t0,
          'group_split_summary':{}}
 for name,_ in corpora:
  for s in ['development','holdout']:
   rr=[x for x in all_events if x['source']==name and x['split']==s]
   ff=[x['first_confirmed_decisive_mistake'] for x in rr if x['first_confirmed_decisive_mistake']]
   summary['group_split_summary'][f'{name}/{s}']={'losses':len(rr),'confirmed':len(ff),'categories':dict(collections.Counter(x['classification'] for x in ff)),
       'median_regret': sorted(x['regret_cp'] for x in ff)[len(ff)//2] if ff else None}
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary['group_split_summary']),flush=True)
