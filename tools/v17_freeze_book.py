#!/usr/bin/env python3
"""Freeze candidate-independent balanced screen/final opening roots."""
import argparse,gzip,hashlib,json,pathlib,random
import chess,chess.engine

FAMILIES=[
 ('screen','Berlin',"e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4 d4 Nd6 Bxc6 dxc6"),
 ('screen','Slav',"d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4 a4 Bf5 e3 e6"),
 ('screen','Pirc',"e4 d6 d4 Nf6 Nc3 g6 Nf3 Bg7 Be2 O-O O-O c6"),
 ('screen','Reti',"Nf3 d5 c4 e6 g3 Nf6 Bg2 Be7 O-O O-O d4 c6"),
 ('final','Sveshnikov',"e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 Nf6 Nc3 e5 Ndb5 d6"),
 ('final','Winawer',"e4 e6 d4 d5 Nc3 Bb4 e5 c5 a3 Bxc3+ bxc3 Ne7"),
 ('final','Panov',"e4 c6 d4 d5 exd5 cxd5 c4 Nf6 Nc3 Nc6 Nf3 Bg4"),
 ('final','Nimzo',"d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Bd3 d5 Nf3 c5"),
 ('final','Gruenfeld',"d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5 e4 Nxc3 bxc3 Bg7"),
 ('final','London',"d4 d5 Nf3 Nf6 Bf4 e6 e3 Bd6 Bg3 O-O Bd3 c5"),
 ('final','Scotch',"e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nc3 Bb4 Nxc6 bxc6"),
 ('final','Queen Gambit Accepted',"d4 d5 c4 dxc4 Nf3 Nf6 e3 e6 Bxc4 c5 O-O a6"),
]
def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def key(b):return ' '.join(b.fen(en_passant='legal').split()[:4])
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('teacher',type=pathlib.Path);p.add_argument('blocked',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
 assert digest(a.teacher)=='0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19'
 with gzip.open(a.blocked,'rt') as f:blocked=set(x.strip() for x in f if x.strip())
 selected=[];seen=set();rejections={'terminal':0,'balance':0,'prior':0,'duplicate':0}
 rng=random.Random(171226)
 with chess.engine.SimpleEngine.popen_uci(str(a.teacher)) as sf:
  assert sf.id['name']=='Stockfish 19';sf.configure({'Threads':1,'Hash':16,'Skill Level':20,'UCI_LimitStrength':False})
  for role,name,prefix in FAMILIES:
   start=chess.Board();uci=[]
   for san in prefix.split():
    m=start.parse_san(san);uci.append(m.uci());start.push(m)
   chosen=None
   for trial in range(12):
    b=start.copy();moves=uci.copy()
    for ply in range(6):
     if b.is_game_over(claim_draw=True):break
     sf.configure({'Clear Hash':None});choices=sf.analyse(b,chess.engine.Limit(nodes=4000),multipv=4)
     best=choices[0]['score'].pov(b.turn).score(mate_score=30000)
     pool=[r['pv'][0] for r in choices if r.get('pv') and best-r['score'].pov(b.turn).score(mate_score=30000)<=70]
     mv=rng.choice(pool);moves.append(mv.uci());b.push(mv)
    if b.is_game_over(claim_draw=True):rejections['terminal']+=1;continue
    sf.configure({'Clear Hash':None});score=sf.analyse(b,chess.engine.Limit(nodes=32000))['score'].white().score(mate_score=30000)
    k=key(b)
    if abs(score)>100:rejections['balance']+=1;continue
    if k in blocked:rejections['prior']+=1;continue
    if k in seen:rejections['duplicate']+=1;continue
    chosen=dict(role=role,name=name,trial=trial,prefix=prefix,uci=' '.join(moves),fen=b.fen(en_passant='legal'),key=k,teacher_white_cp=score)
    seen.add(k);selected.append(chosen);break
   if chosen is None:raise RuntimeError('No balanced novel root for '+name)
   print(role,name,chosen['teacher_white_cp'],flush=True)
 assert len(selected)==12 and len(seen)==12
 a.out.mkdir(exist_ok=True,parents=True)
 for role,n in [('screen',4),('final',8)]:
  group=[r for r in selected if r['role']==role];assert len(group)==n
  (a.out/(role+'-openings.txt')).write_text('# Candidate-independent frozen balanced roots.\n'+'\n'.join(r['uci'] for r in group)+'\n')
 (a.out/'protected-fen4.txt').write_text('\n'.join(sorted(seen))+'\n')
 report=dict(seed=171226,teacher_sha256=digest(a.teacher),prior_exclusion_sha256=digest(a.blocked),prior_unique_keys=len(blocked),teacher_config='full-strength SF19 top-four within 70cp at 4000 nodes; six added plies and 32000-node +/-100 cp assessment; first novel candidate per family, no candidate evaluation',excluded=rejections,roots=selected,selected_overlaps=0)
 (a.out/'opening-audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
