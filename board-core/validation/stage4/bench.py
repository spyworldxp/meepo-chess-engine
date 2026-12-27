"""Record alternating fixed-depth, default-options runs on one Linux logical CPU.

STAGE3 and STAGE4 are the pinned release executables, not engine source trees.
"""
import argparse
import csv
from pathlib import Path
import re
import statistics
import subprocess

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage3", type=Path)
    ap.add_argument("stage4", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cpu", type=int, required=True)
    args = ap.parse_args()
    eng = {"Stage3": args.stage3.resolve(), "Stage4": args.stage4.resolve()}
    def run(name, d):
        line = subprocess.check_output(
            ["taskset", "-c", str(args.cpu), str(eng[name]), "bench", str(d)], text=True, timeout=60
        ).strip()
        match = re.search(r"positions=3 depth=(\d+) quiescence=true nodes=(\d+) time_ms=(\d+) nps=(\d+)", line)
        if not match or int(match[1]) != d:
            raise ValueError(line)
        return tuple(map(int, match.groups()[1:]))
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(("depth","trial","order","engine","cpu","nodes","time_ms","nps"))
        for d in (5, 6):
            values = {name: [] for name in eng}
            for name in eng:
                run(name, d)  # Warm each executable/cache outside the recorded trials.
            for i in range(10):
                for j, name in enumerate(eng if i % 2 == 0 else reversed(eng), start=1):
                    metrics = run(name, d)
                    writer.writerow((d,i+1,j,name,args.cpu,*metrics))
                    values[name].append(metrics)
            for name, records in values.items():
                nodes, ms, nps = zip(*records)
                assert len(set(nodes)) == 1
                print(f"depth {d} {name}: {nodes[0]} nodes; median {statistics.median(ms):g} ms; median {statistics.median(nps):,.0f} NPS")
if __name__ == "__main__":
    main()
