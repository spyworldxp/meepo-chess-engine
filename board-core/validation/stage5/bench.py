"""Alternate cold, pinned processes for hot-accumulator vs classical leaf and full search timings."""
import os, subprocess, sys, time
from pathlib import Path
from statistics import median
exe=Path(sys.argv[1]).resolve(); cpu=int(sys.argv[2]); os.sched_setaffinity(0,{cpu})
names=[("eval","nnue"),("eval","classical")]+[(d,m) for d in ("5","6") for m in ("nnue","classical")]
samples={k:[] for k in names}; lines=["trial\ttype\tmode\toutput"]
for run in range(12):
    for key in (names if run%2==0 else reversed(names)):
        d,m=key
        cmd= [exe,"evalbench",m] if d=="eval" else [exe,"bench",d,"UseNNUE="+str(m=="nnue").lower()]
        v=subprocess.check_output(cmd,text=True).strip()
        if run>=2:
            lines.append(f"{run-1}\t{d}\t{m}\t{v}")
            fields=dict(w.split("=",1) for w in v.split() if "=" in w)
            samples[key].append([int(fields["elapsed_ns"])/int(fields["calls"])] if d=="eval" else [int(fields["nodes"]),int(fields["nps"]),int(fields["time_ms"])])
Path(sys.argv[3]).write_text("\n".join(lines)+"\n")
for k,v in samples.items(): print(*k,"median",*[median(col)for col in zip(*v)])
