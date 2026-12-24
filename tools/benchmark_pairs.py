#!/usr/bin/env python3
"""Run identical, reversed-color opening pairs on a single CPU per pair.
Needs python-chess as in verify_reference.py. Stores all moves and budgets."""
import argparse, concurrent.futures, json, os, tempfile
from datetime import datetime, timezone
from pathlib import Path
from verify_reference import matches

def run_shard(data):
    a, b, ms, cpu, starts, root, shard, ca, re = data
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    opening = root / f"openings-{shard}.txt"
    out = root / f"shard-{shard}.json"
    opening.write_text("\n".join(starts) + "\n")
    matches(a, b, None, ms, opening, out,ca,re)
    return json.loads(out.read_text())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["candidate","reference","openings","output"]: p.add_argument(key)
    p.add_argument("--ms", type=int, default=50)
    p.add_argument("--cpus", help="pin one independent match process per CPU, e.g. 0,1,2")
    p.add_argument("--candidate-root-policy",choices=("classic","ranked","review","challenge"))
    p.add_argument("--reference-root-policy",choices=("classic","ranked","review","challenge"))
    p.add_argument("--candidate-search-refinement",choices=("classic","singular","adaptive","correction"))
    p.add_argument("--reference-search-refinement",choices=("classic","singular","adaptive","correction"))
    a = p.parse_args()
    ca={"Root Policy":a.candidate_root_policy} if a.candidate_root_policy else {};re={"Root Policy":a.reference_root_policy} if a.reference_root_policy else {}
    if a.candidate_search_refinement:ca["Search Refinement"]=a.candidate_search_refinement
    if a.reference_search_refinement:re["Search Refinement"]=a.reference_search_refinement
    starts = [s.strip() for s in Path(a.openings).read_text().splitlines() if s.strip() and not s.startswith("#")]
    cpus = [int(s) for s in a.cpus.split(",")] if a.cpus else [None]
    if not starts or a.ms <= 0 or len(set(cpus))!=len(cpus) or Path(a.output).exists():
        p.error("use fresh output, positive time, distinct CPUs and a nonempty set")
    with tempfile.TemporaryDirectory() as tmp:
        tasks = [(str(Path(a.candidate).resolve()), str(Path(a.reference).resolve()), a.ms, cpu, starts[i::len(cpus)], Path(tmp), i,ca,re)
                 for i, cpu in enumerate(cpus) if starts[i::len(cpus)]]
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            via = list(pool.map(run_shard, tasks))
        report = dict(via[0])
        report["games"] = sorted([g for v in via for g in v["games"]], key=lambda g: (starts.index(g["opening"]),g["candidate_color"]!="white"))
        for f in ["wins","draws","losses","unfinished"]: report[f] = sum(x[f] for x in via)
        report.update(run_date=datetime.now(timezone.utc).strftime("%Y.%m.%d"),cpu_affinity=cpus,opening_file=Path(a.openings).name,threads=1,hash_mib=16,move_overhead_ms=0,stockfish_skill=20,limit_strength=False)
        with open(a.output,"x",encoding="utf8") as f: json.dump(report,f,separators=(",",":"))
        print("Final W/D/L/unfinished:", *[report[k] for k in ["wins","draws","losses","unfinished"]])
if __name__=="__main__":main()
