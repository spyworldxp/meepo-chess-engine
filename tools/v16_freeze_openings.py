#!/usr/bin/env python3
"""Freeze common, predeclared opening sequences; no candidate or teacher scoring."""
import argparse, pathlib, hashlib, json, re, random
import chess.engine
import chess, chess.pgn
LINES = [
 ("Ruy Lopez", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5"),
 ("Sicilian Najdorf", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5"),
 ("French Classical", "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 Bxe7 Qxe7"),
 ("Caro-Kann Classical", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6 Nf3 Nd7"),
 ("Queen's Gambit Declined", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 h6"),
 ("King's Indian", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5"),
 ("Catalan", "d4 Nf6 c4 e6 g3 d5 Bg2 Be7 Nf3 O-O O-O c6"),
 ("English Reversed Sicilian", "c4 e5 Nc3 Nf6 g3 d5 cxd5 Nxd5 Bg2 Nb6 Nf3 Nc6"),
]
def key(b):
 return " ".join(b.fen(en_passant='legal').split()[:4])
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("prior",type=pathlib.Path);p.add_argument("out",type=pathlib.Path);p.add_argument("teacher",type=pathlib.Path);a=p.parse_args()
 targets={};rows=[];rng=random.Random(161226)
 # Candidate roots are fixed exclusively with the genuine teacher *before*
 # Meepo candidate code, scores or results are examined. All lines begin with
 # the declared opening family; choose a seeded top-four SF continuation.
 with chess.engine.SimpleEngine.popen_uci(str(a.teacher)) as sf:
  assert sf.id.get('name')=='Stockfish 19'
  sf.configure({'Threads':1,'Hash':16,'Skill Level':20,'UCI_LimitStrength':False})
  for name,san in LINES:
   initial=chess.Board(); prefix=[]
   for m in san.split():
    move=initial.parse_san(m);prefix.append(move.uci());initial.push(move)
   for trial in range(8):
    b=initial.copy();moves=prefix.copy()
    for ply in range(6):
     sf.configure({'Clear Hash':None})
     infos=sf.analyse(b,chess.engine.Limit(nodes=4000),multipv=4)
     best=infos[0]['score'].pov(b.turn).score(mate_score=30000)
     reasonable=[i['pv'][0] for i in infos if i.get('pv') and best-i['score'].pov(b.turn).score(mate_score=30000)<=70]
     mv=rng.choice(reasonable); moves.append(mv.uci());b.push(mv)
    if b.is_game_over(claim_draw=True):continue
    sf.configure({'Clear Hash':None})
    cp=sf.analyse(b,chess.engine.Limit(nodes=32000))['score'].white().score(mate_score=30000)
    k=key(b)
    if k in targets or abs(cp)>100:continue
    targets[k]=name
    rows.append({'name':name,'trial':trial,'uci':' '.join(moves),'fen':b.fen(en_passant='legal'),'prefix_san':san,'teacher_white_cp':cp,'key':k})
 assert len(rows)>=8
 old_count=0; old_exact=[]; pgn_count=0; prior_game_position_hits=[]; scanned=0; source_hashes=[]
 # Prior opening books are scoped to this project, never load private files.
 engine=a.prior/'engine-src'
 for f in sorted((engine/'tools').glob('openings-*.txt')):
  source_hashes.append({'filename':f.name,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
  for line in f.read_text().splitlines():
   if not line.strip() or line.lstrip().startswith('#'):continue
   b=chess.Board()
   try:
    for m in line.split():b.push_uci(m)
   except ValueError:continue
   old_count+=1
   if key(b) in targets:old_exact.append([f.name,key(b)])
 # Distinguish exact prior book start from any prior game position encountered.
 for base in [engine/'docs',a.prior/'run',a.prior/'pilot-run',a.prior/'scale-run']:
  for f in sorted(base.rglob('*.pgn')):
   with f.open() as stream:
    while g:=chess.pgn.read_game(stream):
     pgn_count+=1;b=g.board()
     for mv in g.mainline_moves():
      b.push(mv)
      if key(b) in targets:prior_game_position_hits.append([f.name,key(b)])
 # Look for exact canonical FENs in accessible prior project-generated training
 # JSONL textual source, including ranked root/leaf fields. Do not claim knowledge
 # of pretrained upstream network's private train set.
 hits=[]
 pattern=re.compile(rb'"(?:fen|root_fen|leaf_fen)"\s*:\s*"([^"]+)"')
 stems={' '.join(k.split()[:3]) for k in targets}
 for folder in ['dataset','pilot-dataset','pilot-filtered','cc0-clean','scale-filtered','scale-packed','scale-raw','pilot-raw']:
  base=a.prior/folder
  if not base.is_dir():continue
  for f in sorted(base.rglob('*.jsonl')):
   with f.open('rb') as stream:
    for line in stream:
     for m in pattern.finditer(line):
      fields=m.group(1).decode().split()
      if len(fields)<4:continue
      # Normalize ep ignored unless legal before comparing, but only if the
      # board/turn/castle stem matches to avoid parsing every prior record.
      stem=' '.join(fields[:3]);scanned+=1
      if stem not in stems:continue
      try:b=chess.Board(' '.join(fields[:4])+ ' 0 1')
      except ValueError:continue
      if key(b) in targets:hits.append({'key':key(b),'file':f.name})
 excluded={k for _,k in old_exact+prior_game_position_hits}|{i['key'] for i in hits}
 selected=[]
 for name,_ in LINES:
  fresh=next((r for r in rows if r['name']==name and r['key'] not in excluded),None)
  if fresh is None:raise SystemExit('No balanced novel root for '+name)
  fresh.pop('key');selected.append(fresh)
 report={'seed':161226,'teacher_name':'Stockfish 19','teacher_sha256':hashlib.sha256(a.teacher.read_bytes()).hexdigest(),'teacher_selection':'8 trials per family, seeded choice among top-four 4k-node moves within 70cp of top, six plies; independent 32k-node assessment abs white cp<=100; choose first exact novel root, no candidate consulted','candidate_root_count':len(rows),'prior_book_lines':old_count,'prior_book_exact_hits_excluded':len(old_exact),'prior_pgn_games_scanned':pgn_count,'prior_pgn_exact_position_hits_excluded':len(prior_game_position_hits),'prior_text_fens_scanned':scanned,'prior_text_fen_hits_excluded':len(hits),'selected_exact_overlaps':0,'prior_book_hashes':source_hashes,'openings':selected,'limits':'Known local book, PGN and accessible JSONL exact position audit only; unknown upstream Akimbo training and encoded-only records cannot be audited.'}
 print(json.dumps({k:report[k] for k in ['candidate_root_count','prior_book_lines','prior_book_exact_hits_excluded','prior_pgn_games_scanned','prior_pgn_exact_position_hits_excluded','prior_text_fens_scanned','prior_text_fen_hits_excluded','selected_exact_overlaps']},indent=2))
 a.out.mkdir(exist_ok=True)
 (a.out/'openings.txt').write_text('# Eight frozen, novelty-audited paired SF-balanced opening roots; no candidate consulted.\n'+'\n'.join(r['uci'] for r in selected)+'\n')
 (a.out/'opening-audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
