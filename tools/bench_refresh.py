#!/usr/bin/env python3
"""Isolated cache / wrapping row kernel throughput and score equality."""
import argparse,json,random,resource,statistics,subprocess,time
from pathlib import Path
import chess
p=argparse.ArgumentParser(description=__doc__);p.add_argument("baseline");p.add_argument("row");p.add_argument("output");p.add_argument("--count",type=int,default=20000);a=p.parse_args()
rng=random.Random(9029);b=chess.Board();fens=[]
for i in range(a.count):
 if i%91==0 or b.is_game_over():b=chess.Board()
 fens.append(b.fen(en_passant="fen"))
 b.push(rng.choice(list(b.legal_moves)))
data="\n".join(fens)+"\n";expected=None;runs=[]
for i in range(5):
 for f in ([a.baseline,a.row] if i%2==0 else [a.row,a.baseline]):
  before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.perf_counter()
  out=subprocess.check_output([f,"pretrained-score"],input=data,text=True);wall=time.perf_counter()-start
  after=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
  assert len(out.splitlines())==len(fens)
  if expected is None:expected=out
  assert out==expected
  runs.append(dict(binary=Path(f).name,cpu_s=cpu,wall_s=wall))
summary={Path(f).name:{"median_cpu_s":statistics.median(x["cpu_s"] for x in runs if x["binary"]==Path(f).name),"median_wall_s":statistics.median(x["wall_s"] for x in runs if x["binary"]==Path(f).name)} for f in [a.baseline,a.row]}
with open(a.output,"x") as o:json.dump({"positions":len(fens),"runs":runs,"summary":summary},o,indent=2)
print(f"{len(fens)} exact cached evaluator outputs for every run; {summary}")
