"""Derive benchmark-only FEN4 protection separate from prior training union."""
import argparse,collections,gzip,hashlib,json,pathlib
import chess,chess.pgn
from .common import digest,write_json_atomic

def key(f):
 z=f.split();assert len(z)==6,f
 return ' '.join(z[:4]) if z[3]=='-' else ' '.join(chess.Board(f).fen(en_passant='legal').split()[:4])
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('kit',type=pathlib.Path);p.add_argument('v16',type=pathlib.Path);p.add_argument('v17_roots',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
 seen=set();counts=collections.Counter();sources=[]
 def board(b):seen.add(key(b.fen(en_passant='legal')))
 def moves(seq,b=None):
  b=chess.Board() if b is None else b;board(b)
  for m in seq:b.push_uci(m);board(b)
 def track(f,role):
  sources.append({'role':role,'filename':f.name,'sha256':digest(f)})
 def book(f,role):
  track(f,role)
  for line in f.read_text().splitlines():
   if line and not line.startswith('#'):moves(line.split());counts['book_lines']+=1
 for f in sorted((a.kit/'engine-src/tools').glob('openings*.txt')):book(f,'prior book')
 for f in sorted(a.kit.glob('*openings.txt')):book(f,'prior book')
 book(a.v16/'openings.txt','V16 frozen book')
 for group,paths in [('prior match',list((a.kit/'engine-src/docs/matches-v5').glob('*.pgn'))+list((a.kit/'run').glob('*.pgn'))+list((a.kit/'pilot-run').glob('*.pgn'))+list((a.kit/'scale-run').glob('*.pgn'))),('V16 match',list((a.v16/'matches').glob('*.pgn')))]:
  for f in sorted(paths):
   track(f,group)
   with f.open() as fp:
    while (g:=chess.pgn.read_game(fp)) is not None:
     assert not g.errors; b=g.board();board(b)
     for m in g.mainline_moves():b.push(m);board(b)
     counts['benchmark_games']+=1
 diag=a.v16/'diagnostic'
 for fname in ('development.json','holdout.json'):
  f=diag/fname;track(f,'V16 diagnostic')
  for g in json.loads(f.read_text()):
   for t in g['trajectory']:seen.add(key(t['fen']))
   e=g['first_confirmed_decisive_mistake']
   if e:
    seen.add(key(e['fen']))
    for x in ('best_analysis','played_analysis'):moves(e[x]['pv']['uci'],chess.Board(e['fen']))
   counts['diagnostic_games']+=1
 for f in diag.glob('*rerun.json'):
  track(f,'V16 rerun')
  for row in json.loads(f.read_text())['rows']:
   moves(row['engine_pv_uci'],chess.Board(row['fen']));counts['diagnostic_reruns']+=1
 track(a.v17_roots,'V17 protected roots')
 new={x.strip() for x in a.v17_roots.read_text().splitlines() if x.strip()}
 assert len(new)==12 and not seen.intersection(new)
 seen|=new
 a.out.mkdir(parents=True,exist_ok=True);f=a.out/'benchmark-protected-fen4.txt.gz'
 with f.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as z:
  for k in sorted(seen):z.write((k+'\n').encode())
 report={'benchmark_only_fens':len(seen),'v17_roots':len(new),'counts':dict(counts),'sources':sources,'sha256':digest(f)}
 write_json_atomic(a.out/'benchmark-protection-audit.json',report)
 print(json.dumps({k:v for k,v in report.items()if k!='sources'}))
if __name__=='__main__':main()
