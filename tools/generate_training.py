#!/usr/bin/env python3
"""Generate original legal games and quiet-position teacher labels over UCI.
No external game corpus, neural parameters, or teacher source is copied.
Requires python-chess==1.999; use an official engine binary as a separate process.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
from pathlib import Path
import chess
import chess.engine


def one_shard(task):
    teacher, starts, start, stop, seed, budget, max_plies, affinity = task
    if affinity is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {affinity})
    results = []
    with chess.engine.SimpleEngine.popen_uci(teacher) as engine:
        options = {k:v for k,v in (("Threads",1),("Hash",16),("Skill Level",20),
                                    ("UCI_LimitStrength",False)) if k in engine.options}
        engine.configure(options)
        for gid in range(start, stop):
            rng = random.Random(seed * 1000003 + gid)
            b = chess.Board()
            for move in starts[gid % len(starts)].split():
                b.push_uci(move)
            game = object()
            # Vary openings independently, without using any external game corpus.
            for _ in range(rng.randrange(2, 7)):
                if b.is_game_over(claim_draw=True):
                    break
                quiet = [m for m in b.legal_moves if not b.is_capture(m) and not b.gives_check(m)]
                pool = quiet or list(b.legal_moves)
                b.push(rng.choice(pool))
            while b.ply() < max_plies and not b.is_game_over(claim_draw=True):
                info = engine.analyse(b, chess.engine.Limit(nodes=budget), game=game)
                cp = info["score"].white().score()
                pv = info.get("pv", [])
                if not pv:
                    break
                move = pv[0]
                assert move in b.legal_moves
                # Search labels are still approximate. Exclude overtly tactical
                # snapshots, positions in check and extreme or forced-mate scores.
                if (cp is not None and abs(cp) <= 1000 and b.ply() >= 10
                        and not b.is_check() and not move.promotion
                        and not b.is_capture(move) and not b.gives_check(move)):
                    results.append((gid, b.fen(en_passant="fen"), cp))
                if rng.random() < 0.045:
                    alternatives = [m for m in b.legal_moves if not b.is_capture(m) and not b.gives_check(m)]
                    if alternatives:
                        move = rng.choice(alternatives)
                b.push(move)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher")
    parser.add_argument("output")
    parser.add_argument("--games",type=int,default=512)
    parser.add_argument("--game-offset",type=int,default=0,help="start game ID; use nonoverlapping ranges for reproducible shards")
    parser.add_argument("--manifest",help="optional fresh JSON provenance file")
    parser.add_argument("--nodes",type=int,default=1400)
    parser.add_argument("--max-plies",type=int,default=100)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--seed",type=int,default=2407)
    parser.add_argument("--openings",default="tools/openings-smoke.txt")
    parser.add_argument("--cpus",help="optional comma-separated worker CPUs")
    args=parser.parse_args()
    if min(args.games,args.nodes,args.workers,args.max_plies)<1 or args.game_offset<0:
        parser.error("positive counts/budgets and nonnegative game offset required")
    starts=[line.strip() for line in Path(args.openings).read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    if not starts:
        parser.error("empty opening set")
    cpus = [int(x) for x in args.cpus.split(",")] if args.cpus else [None] * args.workers
    workers=min(args.workers,args.games,len(cpus))
    chunk=(args.games+workers-1)//workers
    end=args.game_offset+args.games
    tasks=[(args.teacher,starts,start,min(start+chunk,end),args.seed,args.nodes,
            args.max_plies,cpus[i]) for i,start in enumerate(range(args.game_offset,end,chunk))]
    rows=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(one_shard,tasks):
            rows.extend(part)
            print("Collected",len(rows),"positions",flush=True)
    # Stable order; holdout is whole games, not random rows.
    rows.sort(key=lambda x:(x[0],x[1]))
    seen=set()
    counts={"train":0,"holdout":0}
    with open(args.output,"x",encoding="utf-8") as out:
        for gid,fen,cp in rows:
            key=" ".join(fen.split()[:4])
            if key in seen:
                continue
            seen.add(key)
            split="holdout" if gid % 5 == 0 else "train"
            counts[split]+=1
            out.write(json.dumps({"game":gid,"split":split,"fen":fen,"white_cp":cp})+"\n")
    teacher_digest=hashlib.sha256(Path(args.teacher).read_bytes()).hexdigest()
    digest=hashlib.sha256(Path(args.output).read_bytes()).hexdigest()
    manifest={"teacher_sha256":teacher_digest,"dataset_sha256":digest,
              "openings_sha256":hashlib.sha256(Path(args.openings).read_bytes()).hexdigest(),
              "games":args.games,"game_offset":args.game_offset,"nodes":args.nodes,
              "max_plies":args.max_plies,"seed":args.seed,**counts}
    if args.manifest:
        with open(args.manifest,"x",encoding="utf-8") as f:json.dump(manifest,f,indent=2)
    print(json.dumps(manifest),flush=True)


if __name__=="__main__":
    main()
