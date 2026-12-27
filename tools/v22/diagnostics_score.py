#!/usr/bin/env python3
"""Score frozen V22 roots (actual UCI bestmove, not the last complete PV)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics as st
import subprocess
import time
import chess
import chess.engine

DEV = "r4rk1/4b1p1/bq2p3/1pppR1PQ/p7/2PP2P1/PP3PB1/R5K1 b - - 0 22"
STABLE = "ac5f8619f39f7e5a0f171b46547ad7969b7deafe2dccfb08b98ae7714126d8ed"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prove_attack(b, attacker, plies):
    # Complete minimax, no heuristic pruning. Fresh DEV root has halfmove=0
    # and <=6 plies, so neither repetition claim nor move-count draw can be lost.
    # Keep draw checks explicit anyway; a defending claim disproves forced mate.
    count = 0
    def search(n):
        nonlocal count
        count += 1
        if b.is_checkmate():
            return b.turn != attacker
        if n == 0 or b.is_stalemate() or b.is_insufficient_material() or (b.turn != attacker and (b.can_claim_fifty_moves() or b.is_repetition(3))):
            return False
        atk = b.turn == attacker
        if atk and n==1:
            for m in b.legal_moves:
                if not b.gives_check(m):
                    continue
                b.push(m)
                won=b.is_checkmate()
                b.pop()
                if won:
                    return True
            return False
        for m in sorted(b.legal_moves,key=lambda m:(not b.gives_check(m),m.uci())):
            b.push(m)
            won=search(n-1)
            b.pop()
            if won==atk:
                return atk
        return not atk
    won=search(plies)
    return won,count


def run_build(tag,binary,rows,out):
    engine=chess.engine.SimpleEngine.popen_uci(str(Path(binary).resolve()))
    try:
        opts={k:v for k,v in {"Threads":1,"Hash":16,"Skill Level":20,"UCI_LimitStrength":False}.items() if k in engine.options}
        engine.configure(opts)
        report={"sha256":sha(binary),"id":engine.id,"uci_settings":opts,"cases":{}}
        for mode,limit in [("nodes",chess.engine.Limit(nodes=16000)),("time",chess.engine.Limit(time=.050))]:
            cases={}
            for row in [*rows,{"id":"v21_development","fen":DEV}]:
                b=chess.Board(row["fen"])
                start=time.monotonic()
                result=engine.play(b,limit,game=object(),info=chess.engine.INFO_ALL)
                wall=time.monotonic()-start
                m=result.move
                assert m is not None and m in b.legal_moves, (tag,mode,row["id"],m)
                infos={k:result.info.get(k) for k in ("depth","nodes","time")}
                case={**infos,"wall_seconds":round(wall,6),"move":m.uci(),"san":b.san(m)}
                if row["id"]!="v21_development":
                    case["hit"]=m.uci() in row["answers"]
                    if "child_cp" in row:
                        case["regret_cp"]=max(row["child_cp"].values())-row["child_cp"][m.uci()]
                cases[row["id"]]=case
            report["cases"][mode]=cases
        return report
    finally:
        engine.quit()


def bench(bin):
    result=subprocess.run([bin,"bench","11"],check=True,capture_output=True,text=True)
    nodes,sec=re.search(r"bench nodes (\d+) elapsed ([.\d]+)s",result.stdout).groups()
    return {"nodes":int(nodes),"seconds":float(sec)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--stable",required=True);ap.add_argument("--candidate",required=True);ap.add_argument("--sf",required=True)
    ap.add_argument("--cpu",type=int,required=True);ap.add_argument("--candidate-commit",required=True)
    ap.add_argument("--allow-stable-rebuild",action="store_true")
    args=ap.parse_args()
    os.sched_setaffinity(0,{args.cpu})
    source=json.loads(args.roots.read_text()); rows=source["roots"]
    assert sha(args.sf)==source["stockfish_sha256"]
    assert args.allow_stable_rebuild or sha(args.stable)==STABLE
    assert sha(args.stable)!=sha(args.candidate)
    paths={"stable":args.stable,"candidate":args.candidate,"stockfish":args.sf}
    out={"root_sha256":sha(args.roots),"cpu":args.cpu,"candidate_source_commit":args.candidate_commit,"engines":{}}
    for tag,binary in paths.items():
        out["engines"][tag]=run_build(tag,binary,rows,out)
        print("finished",tag,"cold decisions",flush=True)
    benches={"stable":[],"candidate":[]}
    for tag in benches:
        bench(paths[tag])
    for i in range(5):
        for tag in (("stable","candidate") if i%2==0 else ("candidate","stable")):
            benches[tag].append(bench(paths[tag]))
    out["depth11_bench"]=benches
    summary={}
    for tag,engine in out["engines"].items():
        summary[tag]={}
        for mode,cases in engine["cases"].items():
            hits={group:sum(cases[x["id"]]["hit"] for x in rows if x["group"]==group)
                  for group in sorted(set(x["group"] for x in rows))}
            regrets=[cases[x["id"]]["regret_cp"] for x in rows if "child_cp" in x]
            summary[tag][mode]={"hits":hits,"mean_regret_cp":round(st.mean(regrets),3),"dev":cases["v21_development"]["move"]}
    out["summary"]=summary
    unique=sorted({r[m]["dev"] for r in summary.values() for m in r})
    proofs={}
    for move in unique:
        b=chess.Board(DEV);b.push_uci(move)
        won,count=prove_attack(b,b.turn,5)
        proofs[move]={"permits_opponent_mate_le_3":won,"minimax_positions":count}
        print("dev",move,won,count,flush=True)
    out["development_proofs"]=proofs
    c,s=(summary[tag]["nodes"] for tag in ("candidate","stable"))
    h,b=c["hits"],s["hits"]
    speed=st.median(t["seconds"] for t in benches["candidate"])/st.median(t["seconds"] for t in benches["stable"])
    out["speed_ratio"]=round(speed,4)
    out["primary_measurement_checks"]={
        "development_threat":c["dev"]!="a8a7" and not proofs[c["dev"]]["permits_opponent_mate_le_3"],
        "heldout_quiet_gain":h["quiet_attack"]+h["quiet_defense"]>b["quiet_attack"]+b["quiet_defense"] and h["quiet_defense"]>=b["quiet_defense"],
        "checking_tactics":h["checking_tactic"]>=b["checking_tactic"],"kpk":h["kpk"]>=b["kpk"],
        "teacher_regret":c["mean_regret_cp"]<=s["mean_regret_cp"]+10.0,
        "depth11_wall_time":speed<=1.30}
    args.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(json.dumps(out["summary"],indent=2));print(out["primary_measurement_checks"],"ratio",speed)


if __name__=="__main__":
    main()
