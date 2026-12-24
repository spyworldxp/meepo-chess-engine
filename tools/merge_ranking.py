#!/usr/bin/env python3
"""Merge a pilot with fresh groups, excluding pilot test data and exact overlaps.
Independently replay available shallow PV lines and verify each final leaf.
The definitive test split is new games from the balanced generator."""
import argparse,json
from pathlib import Path
import chess
p=argparse.ArgumentParser();p.add_argument('pilot');p.add_argument('fresh');p.add_argument('out');a=p.parse_args()
def read(f):return [json.loads(x) for x in Path(f).read_text().splitlines()]
pilot=[r for r in read(a.pilot)if r['split']!='test'];fresh=read(a.fresh)
assert not {r['game']for r in pilot}&{r['game']for r in fresh}
keys=set();out=[];audited=0
# Fresh held-out roots are reserved first, so overlap drops the development row.
for r in sorted(fresh,key=lambda r:r['split']!='test')+pilot:
 k=' '.join(r['root'].split()[:4])
 if k in keys:continue
 keys.add(k);board=chess.Board(r['root']);assert board.is_valid()
 for c in r['candidates']:
  child=board.copy(stack=False);child.push_uci(c['move']);leaf=chess.Board(c['leaf']);assert leaf.is_valid() and (1 if leaf.turn==board.turn else -1)==c['leaf_root_sign']
  if 'pv' in c:
   for mv in c['pv']:child.push_uci(mv)
   assert child.fen(en_passant='fen')==leaf.fen(en_passant='fen');audited+=1
 out.append(r)
Path(a.out).write_text(''.join(json.dumps(r,separators=(',',':'))+'\n'for r in out))
print(json.dumps(dict(roots=len(out),replayed_fresh_candidate_paths=audited,splits={s:sum(r['split']==s for r in out)for s in ('train','validation','test')})))
