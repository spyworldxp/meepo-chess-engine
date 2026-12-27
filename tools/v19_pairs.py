#!/usr/bin/env python3
"""Run the pre-registered V19 panel on up to four distinct (non-SMT) local CPUs."""
import argparse, concurrent.futures, contextlib, datetime, gzip, json, os, statistics
from pathlib import Path
from verify_reference import matches
from export_matches import export

def lane(arg):
    laneid, cpus, openings, rows, raw=arg
    cpu=cpus[laneid];os.sched_setaffinity(0,{cpu})
    for k in range(laneid,len(openings),len(cpus)):
        book=raw/f"opening-{k:02d}.txt";book.write_text(openings[k]+'\n')
        # Rotate order between openings so one candidate doesn't always run first.
        for shift in range(len(rows)):
            name,a,b,n,ms=rows[(k+shift)%len(rows)]
            path=raw/f"{name}-{k:02d}.json"
            with (raw/f"{name}-{k:02d}.log").open('x') as log, contextlib.redirect_stdout(log):
                matches(a,b,n,ms,book,path)
            out=json.loads(path.read_text())
            print(f"{name} pair {k+1}/{len(openings)} CPU {cpu}: WDLu {out['wins']} {out['draws']} {out['losses']} {out['unfinished']}",flush=True)

def main():
    p=argparse.ArgumentParser()
    for opt in ('candidate','stable','sf19','v18','openings','scratch','publish'):p.add_argument(opt, type=Path)
    p.add_argument('--cpus',default='12,13,14,15')
    args=p.parse_args()
    cpus=list(map(int,args.cpus.split(',')))
    if not 1<=len(cpus)<=4 or len(cpus)!=len(set(cpus)):p.error('use one to four different CPUs')
    starts=[s.strip() for s in args.openings.read_text().splitlines() if s.strip() and not s.startswith('#')]
    assert len(starts)==len(set(starts))==8
    c,s,f,old=map(lambda x:str(x.resolve()),(args.candidate,args.stable,args.sf19,args.v18))
    pairs=[('v19-stable',c,s),('v19-sf19',c,f),('stable-sf19',s,f)]
    rows=[(name+'-'+mode,a,b,n,ms) for mode,n,ms in [('16kn',16000,None),('50ms',None,50)] for name,a,b in pairs]
    rows.append(('v19-v18-50ms',c,old,None,50))
    raw=args.scratch; raw.mkdir(parents=True,exist_ok=False)
    pub=args.publish;pub.mkdir(parents=True,exist_ok=False)
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        list(pool.map(lane,[(i,cpus,starts,rows,raw) for i in range(len(cpus))]))
    summary={}
    for name,a,b,n,ms in rows:
        shards=[json.loads((raw/f"{name}-{k:02d}.json").read_text()) for k in range(len(starts))]
        d=dict(shards[0]);d['games']=[g for sh in shards for g in sh['games']]
        for key in ('wins','draws','losses','unfinished'): d[key]=sum(sh[key] for sh in shards)
        d.update(opening_file=args.openings.name,run_date=datetime.datetime.now(datetime.timezone.utc).strftime('%Y.%m.%d'),cpu_affinity=cpus,sites='one local Linux host; same pinned logical CPU for both colors/players within each opening pair',skill=20,limit_strength=False)
        full=raw/(name+'.json');full.write_text(json.dumps(d,separators=(',',':')))
        pn=pub/(name+'.pgn')
        who=name.split('-')
        labels={'sf19':'Stockfish 19','stable':'Meepo stable 1113e0d','v18':'Meepo V18 reply history','v19':'Meepo V19 exact-reply mask'}
        export(full,pn,labels[who[0]],labels[who[1]])
        pn.write_text(pn.read_text().replace('[Site "Cloud test host"]','[Site "Local Linux research host"]').replace('[MoveTimeMs "None"]','[NodesPerMove "16000"]'))
        (pub/(name+'.json.gz')).write_bytes(gzip.compress(full.read_bytes(),mtime=0))
        summary[name]={k:v for k,v in d.items() if k!='games'}
        for side in ('candidate','reference'):
            samples=[v for g in d['games'] for v in g[side]]
            summary[name][side+'_median_ms']=round(statistics.median(v['response_ms'] for v in samples),2)
            # INFO_BASIC may omit depth; don't impute it.
            depths=[v['depth'] for v in samples if v['depth'] is not None]
            summary[name][side+'_median_depth']=statistics.median(depths) if depths else None
    (pub/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
