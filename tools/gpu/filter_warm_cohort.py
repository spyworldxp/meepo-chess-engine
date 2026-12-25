"""Remove any pilot record touching a position the warm-start model previously saw.

Bounded research pilot; indexes canonical FEN keys for the base dataset's complete
train, validation and test sidecars in RAM. Never changes a label, game or split.
Raw generation input is preserved separately. Run only on a new output directory.
"""
import argparse
import collections
import json
from pathlib import Path
import chess
from .common import digest, read_json, safe_relative, write_json_atomic


def canonical(fen):
    # With no en-passant target the first four fields already reflect the same
    # canonical key as python-chess. For an ep target use legal ep, not raw ep.
    fields = fen.split()
    if len(fields) != 6:
        raise ValueError("expected full FEN")
    return " ".join(fields[:4]) if fields[3] == "-" else " ".join(chess.Board(fen).fen().split()[:4])


def positions(r):
    if r["kind"] == "static":
        return [canonical(r["fen"])]
    if r["kind"] != "ranking":
        raise ValueError("unexpected record kind")
    return [canonical(r["root"])] + [canonical(c["fen"]) for c in r["candidates"]]


def run(base, raw, out, expect):
    if out.exists():
        raise ValueError("use fresh output; do not overwrite")
    base_manifest = base / "dataset.json"
    data = read_json(base_manifest)
    seen = set()
    base_games = set()
    for shard in data["shards"]:
        f = safe_relative(shard["records_file"], base)
        if digest(f) != shard["records_sha256"]:
            raise ValueError("warm-start sidecar hash mismatch")
        with f.open() as rows:
            for line in rows:
                r = json.loads(line)
                base_games.add(r["game"])
                seen.update(positions(r))
    sources = sorted(raw.glob("*.manifest.json"))
    if not sources or len(sources) != expect or any(raw.glob("*.lock")):
        raise ValueError("expected all complete raw shards and no active writer")
    out.mkdir()
    result = {"base_manifest_sha256": digest(base_manifest), "base_unique_fens": len(seen),
              "base_games": len(base_games), "expected_source_shards": expect, "raw_records": 0,
              "dropped_prior_position": 0, "retained": 0, "sources": {}}
    for mf in sources:
        m = read_json(mf)
        if m["source"] != "original-generated":
            raise ValueError("only use locally generated pilot shards")
        src = safe_relative(m["file"], raw)
        if src.name != m["file"] or digest(src) != m["sha256"]:
            raise ValueError("invalid source path or digest")
        lines = []
        split = collections.Counter()
        kind = collections.Counter()
        with src.open() as rows:
            for line in rows:
                r = json.loads(line)
                if r["game"] in base_games:
                    raise ValueError("warm-start game ID reused")
                result["raw_records"] += 1
                if any(pos in seen for pos in positions(r)):
                    result["dropped_prior_position"] += 1
                    continue
                lines.append(line)
                split[r["split"]] += 1
                kind[r["kind"]] += 1
        result["sources"][mf.name] = {"original_manifest": digest(mf), "retained": len(lines)}
        if not lines:
            continue
        dst = out / src.name
        dst.write_text("".join(lines))
        m.update(counts=dict(split), kinds=dict(kind), sha256=digest(dst), bytes=dst.stat().st_size,
                 parent_raw_manifest_sha256=digest(mf), parent_raw_sha256=digest(src),
                 disjoint_from_dataset=result["base_manifest_sha256"])
        write_json_atomic(out / mf.name, m)
        result["retained"] += len(lines)
    write_json_atomic(out / "filter-audit.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "raw", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--expected-shards", type=int, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.base, a.raw, a.output, a.expected_shards), sort_keys=True))
