#!/usr/bin/env python3
"""Trace all seven selected v6 loss positions at fixed total node budgets.
Reports root order, score/bound, completed depth and actual search allocation.
This is a diagnostic, not a held-out strength suite."""
import argparse,json, subprocess, re
from pathlib import Path
import chess

TRACE=re.compile(r"^info string root depth (\d+) move (\S+) score (-?\d+) bound (\S+) searched_depth (\d+) nodes (\d+) probes (\d+)$")
def run_one(engine, fen, policy, nodes, count, forced=None):
    b=chess.Board(fen)
    with subprocess.Popen([engine],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as p:
        def send(s):p.stdin.write(s+"\n");p.stdin.flush()
        send("uci")
        while p.stdout.readline().strip()!="uciok":
            assert p.poll() is None
        for s in ("Hash value 16",f"Root Policy value {policy}","Root Trace value true",f"MultiPV value {count}"):
            send("setoption name "+s)
        send("isready")
        while p.stdout.readline().strip()!="readyok":assert p.poll() is None
        send("position fen "+fen)
        send("go nodes "+str(nodes)+(" searchmoves "+" ".join(forced) if forced else ""))
        traces={};lines={};best=None
        for line in p.stdout:
            line=line.strip()
            if m:=TRACE.match(line):
                d,move,score,bound,depth,used,probes=m.groups()
                assert chess.Move.from_uci(move) in b.legal_moves
                traces.setdefault(int(d),[]).append(dict(move=move,score=int(score),bound=bound,searched_depth=int(depth),nodes=int(used),probes=int(probes)))
            elif line.startswith("info depth "):
                q=line.split()
                d=int(q[2]);n=int(q[q.index("nodes")+1]);assert n<=nodes
                pv=q[q.index("pv")+1:];test=b.copy()
                for m in pv:test.push_uci(m)
                lines.setdefault(d,[]).append(dict(rank=int(q[q.index("multipv")+1]) if "multipv" in q else 1,score=" ".join(q[q.index("score")+1:q.index("nodes")]),nodes=n,pv=pv))
            elif line.startswith("bestmove "):
                best=line.split()[1];assert chess.Move.from_uci(best) in b.legal_moves;break
        send("quit");p.wait(timeout=5)
    assert best
    for d,cs in traces.items():
        expected={m.uci() for m in b.legal_moves} if not forced else set(forced)
        assert {c["move"] for c in cs}==expected and len(cs)==len(expected), (d,cs)
        assert sum(c["nodes"] for c in cs)<=lines[d][0]["nodes"]
        for c in cs:
            assert c["searched_depth"]<=d
            assert (c["bound"]=="screened")== (c["searched_depth"]<d)
    if lines:
        assert lines[max(lines)][0]["pv"][0]==best
    return dict(policy=policy,nodes_limit=nodes,multipv=count,restricted=forced,bestmove=best,traces=traces,lines=lines)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("engine");p.add_argument("output")
    p.add_argument("--losses",default="docs/matches-v5/loss-review.json")
    a=p.parse_args();events=[x["first_large_drop"] for x in json.loads(Path(a.losses).read_text())["events"] if x["first_large_drop"]]
    output=[]
    for row in events:
        f=row["fen"];cases=[]
        for policy in ("classic","ranked","review","challenge"):
            for nodes in (20000,100000):
                x=run_one(a.engine,f,policy,nodes,1);cases.append(x)
                print(row["fullmove"],policy,nodes,x["bestmove"],max(x["traces"],default=0),flush=True)
        if row["fullmove"]==32:
            for policy in ("classic","ranked","review","challenge"):
                x=run_one(a.engine,f,policy,500000,1);cases.append(x)
                print(row["fullmove"],policy,500000,x["bestmove"],max(x["traces"],default=0),flush=True)
            x=run_one(a.engine,f,"ranked",500000,3,["c4d6","f7f5","c4b6"]);cases.append(x)
        output.append(dict(position=row,cases=cases))
    with open(a.output,"x",encoding="utf-8") as f:json.dump(output,f,separators=(",",":"))
if __name__=="__main__":main()
