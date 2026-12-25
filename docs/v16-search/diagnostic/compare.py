#!/usr/bin/env python3
"""Score frozen engine choices vs fixed-node SF19 on development or reserved holdout diagnostics."""
import argparse,hashlib,json,pathlib,statistics,time
import chess,chess.engine
p=argparse.ArgumentParser()
p.add_argument('--fixture',required=True,type=pathlib.Path)
p.add_argument('--engine',required=True,type=pathlib.Path)
p.add_argument('--teacher',required=True,type=pathlib.Path)
p.add_argument('--output',required=True,type=pathlib.Path)
p.add_argument('--source',default='stable-100ms')
p.add_argument('--budgets',nargs='+',type=int,default=[32000,128000])
a=p.parse_args()
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
events=[(g,g['first_confirmed_decisive_mistake']) for g in json.loads(a.fixture.read_text()) if g['source']==a.source and g['first_confirmed_decisive_mistake']]
assert events
assert sha(a.teacher)=='0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19'
rows=[]; t0=time.monotonic()
with chess.engine.SimpleEngine.popen_uci(str(a.engine),timeout=30) as ee,chess.engine.SimpleEngine.popen_uci(str(a.teacher),timeout=30) as sf:
 if 'Threads' in ee.options:ee.configure({'Threads':1})
 if 'Hash' in ee.options:ee.configure({'Hash':16})
 sf.configure({'Threads':1,'Hash':16,'Skill Level':20,'UCI_LimitStrength':False})
 for g,e in events:
  board=chess.Board()
  for m in e['game_moves_before']:board.push_uci(m)
  assert board.fen()==e['fen']
  for nodes in a.budgets:
   if 'Clear Hash' in ee.options:ee.configure({'Clear Hash':None})
   info=ee.analyse(board,chess.engine.Limit(nodes=nodes),game=object())
   pv=info['pv']; move=pv[0]; assert board.is_legal(move)
   q=board.copy(stack=False); san=[]
   for m in pv: assert q.is_legal(m); san.append(q.san(m));q.push(m)
   if move.uci()==e['played']:score=e['played_cp']; teacher_depth=e['played_analysis']['depth']; teacher_nodes=e['played_analysis']['nodes']
   elif move.uci()==e['best']:score=e['best_cp'];teacher_depth=e['best_analysis']['depth'];teacher_nodes=e['best_analysis']['nodes']
   else:
    sf.configure({'Clear Hash':None})
    ref=sf.analyse(board,chess.engine.Limit(nodes=180000),root_moves=[move])
    assert ref['pv'][0]==move
    score=ref['score'].pov(board.turn).score(mate_score=10000);teacher_depth=ref.get('depth');teacher_nodes=ref.get('nodes')
   regret=max(0,e['best_cp']-score)
   row={'source_game_index':g['source_game_index'],'opening_id':g['opening_id'],'fen':e['fen'],'historical_played':e['played'],'historical_regret_cp':e['regret_cp'],
        'teacher_best':e['best'],'teacher_best_cp':e['best_cp'],'nodes_limit':nodes,'engine_move':move.uci(),'engine_move_san':board.san(move),'engine_depth':info.get('depth'),
        'engine_nodes_reported':info.get('nodes'),'engine_pv_uci':[m.uci() for m in pv],'engine_pv_san':san,
        'teacher_chosen_cp':score,'teacher_chosen_depth':teacher_depth,'teacher_chosen_nodes':teacher_nodes,'teacher_regret_cp':regret,'teacher_rating':'confirmed decisive loss persists' if score<=-180 and e['best_cp']-score>=120 else 'not same decisive threshold'}
   rows.append(row)
   print(f"#{g['source_game_index']} {nodes}: {board.san(move)} depth {info.get('depth')}, teacher {score:+} cp vs best {e['best_cp']:+} (regret {regret}); historical {e['played_san']} regret {e['regret_cp']}",flush=True)
 summary={'engine':ee.id,'engine_sha256':sha(a.engine),'teacher':sf.id,'teacher_sha256':sha(a.teacher),'fixture_sha256':sha(a.fixture),'source':a.source,'events':len(events),'elapsed':time.monotonic()-t0,'summary':{}}
 for n in a.budgets:
  r=[x for x in rows if x['nodes_limit']==n]
  summary['summary'][str(n)]={'positions':len(r),'teacher_best_moves':sum(x['engine_move']==x['teacher_best'] for x in r),
                                'historical_move_repeats':sum(x['engine_move']==x['historical_played'] for x in r),
                                'mean_regret_cp':statistics.mean(x['teacher_regret_cp'] for x in r),'median_depth':statistics.median(x['engine_depth'] for x in r),
                                'decisive_loss_persists':sum(x['teacher_rating']=='confirmed decisive loss persists' for x in r)}
 with a.output.open('x') as f:json.dump({'summary':summary,'rows':rows},f,indent=2)
 print(json.dumps(summary['summary']),flush=True)
