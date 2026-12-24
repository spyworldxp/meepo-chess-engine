#!/usr/bin/env python3
"""Deterministic equal-node reference matches isolate evaluation vs CPU cost.
An auxiliary experiment, NOT a substitute for the equal-clock Stockfish target."""
import argparse,concurrent.futures,json,os,tempfile
from pathlib import Path
from datetime import datetime,timezone
from verify_reference import matches
def one(t):
    ca,re,n,cpu,starts,root,idx=t;os.sched_setaffinity(0,{cpu});book=root/f'b{idx}.txt';report=root/f'm{idx}.json';book.write_text('\n'.join(starts)+'\n');matches(ca,re,n,None,book,report);return json.loads(report.read_text())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('candidate');p.add_argument('reference');p.add_argument('openings');p.add_argument('out');p.add_argument('--nodes',type=int,default=8000);p.add_argument('--cpus',default='6,7,8');a=p.parse_args()
    starts=[s for s in Path(a.openings).read_text().splitlines() if s and not s.startswith('#')];cs=list(map(int,a.cpus.split(',')));assert not Path(a.out).exists() and len(cs)==len(set(cs)) and a.nodes>0
    with tempfile.TemporaryDirectory() as tmp:
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(cs)) as pool:shards=list(pool.map(one,[(str(Path(a.candidate).resolve()),str(Path(a.reference).resolve()),a.nodes,c,starts[i::len(cs)],Path(tmp),i)for i,c in enumerate(cs)if starts[i::len(cs)]]))
    out=dict(shards[0]);out.update(games=sorted([g for s in shards for g in s['games']],key=lambda g:(starts.index(g['opening']),g['candidate_color']!='white')),opening_file=Path(a.openings).name,cpu_affinity=cs,run_date=datetime.now(timezone.utc).strftime('%Y.%m.%d'))
    for k in ('wins','draws','losses','unfinished'):out[k]=sum(s[k] for s in shards)
    Path(a.out).write_text(json.dumps(out,separators=(',',':')));print({k:out[k] for k in ('wins','draws','losses','unfinished')})
