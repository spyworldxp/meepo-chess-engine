#!/usr/bin/env python3
"""Measure selected logical CPUs' host steal under a short fixed busy load."""
import argparse,json,multiprocessing,os,time
from pathlib import Path
def snapshot(cpus):
    wanted={'cpu'+str(c) for c in cpus}
    return {v.split()[0]:list(map(int,v.split()[1:9]))for v in Path('/proc/stat').read_text().splitlines()if v.split() and v.split()[0]in wanted}
def work(cpu,duration,go):
    os.sched_setaffinity(0,{cpu});go.wait();end=time.monotonic()+duration;x=1
    while time.monotonic()<end:
        for _ in range(1024):x=((x*1664525+1013904223)^x)>>1&0xffffffff
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpus',required=True);p.add_argument('--seconds',type=float,default=8);p.add_argument('--out',required=True);a=p.parse_args()
    cpus=list(map(int,a.cpus.split(',')));assert a.seconds>0 and len(cpus)==len(set(cpus))
    go=multiprocessing.Event();workers=[multiprocessing.Process(target=work,args=(c,a.seconds,go))for c in cpus]
    for w in workers:w.start()
    before=snapshot(cpus);go.set()
    for w in workers:w.join()
    after=snapshot(cpus);assert all(w.exitcode==0 for w in workers)
    metrics={}
    for k,v in before.items():
        t=[a-b for a,b in zip(after[k],v)];total=sum(t);assert total>0
        metrics[k]=dict(steal_pct=round(100*t[7]/total,3),busy_pct=round(100*sum(t[:3])/total,3))
    result=dict(cpus=cpus,seconds=a.seconds,metrics=metrics,host_contention_high=any(v['steal_pct']>20 for v in metrics.values()))
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
