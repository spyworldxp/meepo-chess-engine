#!/usr/bin/env python3
"""Exact Python-export/Rust inference parity and independent label metrics."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess


def score(binary,rows):
    fens="\n".join(r["fen"] for r in rows)+"\n"
    lines=subprocess.check_output([binary,"nnue-score"],input=fens,text=True).splitlines()
    assert len(lines)==len(rows),"wrong score count"
    return list(map(int,lines))


def metrics(target,pred):
    errors=[a-b for a,b in zip(target,pred)]
    sign=lambda x:(x>0)-(x<0)
    return {"mae":statistics.mean(abs(e) for e in errors),
            "rmse":math.sqrt(statistics.mean(e*e for e in errors)),
            "sign_agreement":statistics.mean(sign(a)==sign(b) for a,b in zip(target,pred))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate")
    p.add_argument("--parity",required=True)
    p.add_argument("--dataset",help="separately generated, unseen teacher-labelled JSONL")
    p.add_argument("--baseline",help="classical Meepo binary with features CLI")
    p.add_argument("--training",help="optional primary dataset to verify the independent corpus shares no board states")
    a=p.parse_args()
    rows=[json.loads(l) for l in Path(a.parity).read_text().splitlines()]
    actual=score(a.candidate,rows)
    errors=[i for i,(row,got) in enumerate(zip(rows,actual)) if row["white_cp"]!=got]
    if errors:raise AssertionError(f"quantized parity failed: {errors[:10]}")
    print(f"Exact integer parity: {len(rows)}/{len(rows)}",flush=True)
    if a.dataset:
        data=[json.loads(l) for l in Path(a.dataset).read_text().splitlines()]
        if a.training:
            identity=lambda row:" ".join(row["fen"].split()[:4])
            with open(a.training,encoding="utf-8") as src:
                seen={identity(json.loads(line)) for line in src}
            overlap=sum(identity(row) in seen for row in data)
            if overlap:raise ValueError(f"independent holdout contains {overlap} training board states")
            print("No shared board states with primary corpus",flush=True)
        target=[r["white_cp"] for r in data]
        result={"positions":len(data),"dataset_sha256":hashlib.sha256(Path(a.dataset).read_bytes()).hexdigest(),
                "candidate":metrics(target,score(a.candidate,data))}
        if a.baseline:
            fens="\n".join(r["fen"] for r in data)+"\n"
            lines=subprocess.check_output([a.baseline,"features"],input=fens,text=True).splitlines()[1:]
            predictions=[int(line.split("\t")[1]) for line in lines]
            assert len(predictions)==len(target)
            result["classical"]=metrics(target,predictions)
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
