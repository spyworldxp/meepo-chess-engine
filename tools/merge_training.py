#!/usr/bin/env python3
"""Validate and merge nonoverlapping deterministic teacher-label shards.
A temporary SQLite key index permits global deduplication without keeping the
entire set of positions in memory. No external service is accessed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile


def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument("--manifest",required=True)
    p.add_argument("--shard",action="append",nargs=2,required=True,metavar=("JSONL","MANIFEST"))
    args=p.parse_args()
    if Path(args.output).exists() or Path(args.manifest).exists():
        p.error("output and manifest must not already exist")
    shards=[]
    for dataset,manifest in args.shard:
        m=json.loads(Path(manifest).read_text())
        if digest(dataset)!=m["dataset_sha256"]:
            raise ValueError("shard digest mismatch")
        if int(m["games"])<1 or int(m["game_offset"])<0:
            raise ValueError("invalid game ID range")
        shards.append((dataset,m))
    shards.sort(key=lambda s:s[1]["game_offset"])
    invariant=("teacher_sha256","openings_sha256","nodes","max_plies","seed")
    settings={k:shards[0][1][k] for k in invariant}
    end=-1
    for _,m in shards:
        if any(m[k]!=v for k,v in settings.items()):
            raise ValueError("shard provenance or teacher settings differ")
        if m["game_offset"]<end:raise ValueError("overlapping game ID ranges")
        end=m["game_offset"]+m["games"]
    counts={"train":0,"holdout":0,"duplicates":0}
    with tempfile.TemporaryDirectory(prefix="meepo-dataset-index-") as tmp:
        db=sqlite3.connect(Path(tmp)/"keys.sqlite")
        db.execute("CREATE TABLE seen (position TEXT PRIMARY KEY) WITHOUT ROWID")
        with open(args.output,"x",encoding="utf-8") as out:
            for path,m in shards:
                raw={"train":0,"holdout":0}
                with open(path,encoding="utf-8") as src:
                    for line in src:
                        row=json.loads(line)
                        gid=int(row["game"]);split="holdout" if gid%5==0 else "train"
                        if not (m["game_offset"]<=gid<m["game_offset"]+m["games"]) or row["split"]!=split:
                            raise ValueError("invalid game or split in shard")
                        raw[split]+=1
                        fields=row["fen"].split()
                        if len(fields)!=6:raise ValueError("invalid FEN fields")
                        key=" ".join(fields[:4])
                        cur=db.execute("INSERT OR IGNORE INTO seen VALUES (?)",(key,))
                        if cur.rowcount==0:
                            counts["duplicates"]+=1
                            continue
                        out.write(json.dumps(row)+"\n")
                        counts[split]+=1
                if any(raw[k]!=m[k] for k in raw):raise ValueError("shard row count mismatch")
                db.commit()
        db.close()
    manifest={**settings,**counts,"dataset_sha256":digest(args.output),
              "shard_ranges":[{"game_offset":m["game_offset"],"games":m["games"],"dataset_sha256":m["dataset_sha256"]} for _,m in shards]}
    with open(args.manifest,"x",encoding="utf-8") as f:json.dump(manifest,f,indent=2)
    print(json.dumps(manifest))


if __name__=="__main__":
    main()
