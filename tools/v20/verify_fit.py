#!/usr/bin/env python3
"""Check independent integer deployment parity for every frozen labeled FEN."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(binary, fens):
    out = subprocess.run([str(binary.resolve()), "residual-features"], input=fens,
                         text=True, capture_output=True, check=True).stdout
    return [list(map(int, s.split("\t"))) for s in out.splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("labels", "metrics", "model", "baseline", "candidate", "report"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    meta = json.loads(a.metrics.read_text())
    assert meta["labels_sha256"] == sha(a.labels)
    assert meta["model_source_sha256"] == sha(a.model)
    assert meta["extractor_sha256"] == sha(a.baseline)
    q = meta["selected_weights"]
    cap = meta["cap_cp"]
    scale = meta["fixed_point_scale"]
    with gzip.open(a.labels, "rt") as f:
        rows = [json.loads(line) for line in f]
    fens = "\n".join(r["fen"] for r in rows) + "\n"
    base, new = run(a.baseline, fens), run(a.candidate, fens)
    assert len(base) == len(new) == len(rows)
    result = Counter()
    max_delta = 0
    for row, old, now in zip(rows, base, new):
        cp, converted, zero, *features = old
        assert len(features) == len(q) and zero == 0
        assert now[:2] == old[:2] and now[3:] == features
        # Signed division truncates toward zero, independently of PyTorch.
        v = sum(x * w for x, w in zip(features, q))
        integer = (abs(v) // scale) * (-1 if v < 0 else 1)
        delta = max(-cap, min(cap, integer))
        expected = 0 if converted else max(-29000, min(29000, cp + delta)) - cp
        assert abs(expected) <= cap and now[2] == expected, (row["fen"], now[2], expected)
        result["positions_reproduced"] += 1
        result["converted_unchanged"] += converted
        result["nonzero_delta"] += expected != 0
        result["delta_saturated"] += abs(expected) == cap
        max_delta = max(max_delta, abs(expected))
    result = dict(result, max_abs_delta=max_delta, labels_sha256=sha(a.labels),
                  baseline_sha256=sha(a.baseline), candidate_sha256=sha(a.candidate),
                  model_source_sha256=sha(a.model))
    a.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
