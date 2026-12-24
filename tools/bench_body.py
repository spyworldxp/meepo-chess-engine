#!/usr/bin/env python3
"""Interleaved integrated bench and cache-vs-rebuild body throughput."""
import argparse,json,os,re,statistics,subprocess,resource
from pathlib import Path
from body_data import sha
def main():
 p=argparse.ArgumentParser();p.add_argument('base');p.add_argument('zero');p.add_argument('candidate');p.add_argument('out');p.add_argument('--cpu',type=int,default=4);p.add_argument('--rounds',type=int,default=4);a=p.parse_args()
 os.sched_setaffinity(0,{a.cpu});paths={k:str(Path(v).resolve())for k,v in [('baseline',a.base),('zero_body',a.zero),('candidate',a.candidate)]}
 inner=[]
 for k in ('zero_body','candidate'):
  for _ in range(3):
   text=subprocess.check_output([paths[k],'body-bench','10000'],text=True)
   m=re.search(r'positions (\d+) incremental_ns ([.\d]+) full_ns ([.\d]+) speedup ([.\d]+) checksum (-?\d+)',text);assert m,text
   inner.append(dict(variant=k,positions=int(m[1]),incremental_ns=float(m[2]),full_ns=float(m[3]),speedup=float(m[4]),checksum=int(m[5])))
 rows=[];names=list(paths)
 for i in range(a.rounds):
  for k in (names[i%3:]+names[:i%3])[::(1 if i%2==0 else -1)]:
   before=resource.getrusage(resource.RUSAGE_CHILDREN)
   text=subprocess.check_output([paths[k],'bench','8'],text=True)
   after=resource.getrusage(resource.RUSAGE_CHILDREN)
   cpu=(after.ru_utime-before.ru_utime)+(after.ru_stime-before.ru_stime)
   m=re.search(r'bench nodes (\d+) elapsed ([.\d]+)s nps (\d+)',text);assert m,text
   rows.append(dict(variant=k,nodes=int(m[1]),elapsed=float(m[2]),nps=int(m[3]),cpu_seconds=cpu,cpu_nps=int(m[1])/cpu,positions=[l for l in text.splitlines()if l.startswith('position')]))
 b=[r for r in rows if r['variant']=='baseline'];z=[r for r in rows if r['variant']=='zero_body']
 assert all(r['nodes']==b[0]['nodes'] and r['positions']==b[0]['positions']for r in z), (b[0],z[0])
 medcpu={k:statistics.median(r['cpu_nps']for r in rows if r['variant']==k)for k in paths}
 med={k:statistics.median(r['nps']for r in rows if r['variant']==k)for k in paths}
 result=dict(cpu=a.cpu,rounds=a.rounds,baseline_zero_same_nodes_and_pv=True,binary_sha256={k:sha(v)for k,v in paths.items()},cache_bench=inner,integrated=rows,median_nps=med,zero_relative_nps=med['zero_body']/med['baseline'],candidate_relative_nps=med['candidate']/med['baseline'],median_cpu_nps=medcpu,zero_relative_cpu_nps=medcpu['zero_body']/medcpu['baseline'],candidate_relative_cpu_nps=medcpu['candidate']/medcpu['baseline'])
 Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items()if k not in ('integrated','cache_bench')}))
if __name__=='__main__':main()
