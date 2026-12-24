#!/usr/bin/env python3
"""Interleaved fixed-depth timed ablations on one CPU; exact tree gate first."""
import argparse,json,random,re,statistics,subprocess,time,resource
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument("output");p.add_argument("binaries",nargs="+");p.add_argument("--depth",type=int,default=10);p.add_argument("--repeats",type=int,default=5);a=p.parse_args()
runs=[];expected=None;rng=random.Random(9011)
for rep in range(a.repeats):
 order=a.binaries[:];rng.shuffle(order)
 for f in order:
  before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.perf_counter();text=subprocess.check_output([f,"bench",str(a.depth)],text=True);wall=time.perf_counter()-start
  after=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=(after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime)
  lines=re.findall(r'^position .*$',text,re.M);m=re.search(r'bench nodes (\d+) elapsed ([\d.]+)s nps (\d+)',text)
  if len(lines)!=4 or not m:raise ValueError(text)
  if expected is None:expected=lines
  assert lines==expected,(f,lines,expected)
  row=dict(binary=Path(f).name,trial=rep,nodes=int(m[1]),engine_s=float(m[2]),wall_s=wall,cpu_s=cpu,nps=int(m[3]),results=lines)
  runs.append(row);print(row['binary'],row['trial'],row['engine_s'],flush=True)
out={}
for f in a.binaries:
 name=Path(f).name;x=[r for r in runs if r["binary"]==name];out[name]={"median_engine_s":statistics.median(r["engine_s"] for r in x),"median_wall_s":statistics.median(r["wall_s"] for r in x),"median_cpu_s":statistics.median(r["cpu_s"] for r in x),"nodes":x[0]["nodes"],"all_engine_s":[r["engine_s"] for r in x]}
with open(a.output,"x") as fp:json.dump({"depth":a.depth,"repeats":a.repeats,"summary":out,"runs":runs},fp,indent=2)
print(json.dumps(out,indent=2))
