#!/usr/bin/env python3
"""Exact node-budget differential checks for behavior-preserving changes."""
import argparse,contextlib,hashlib,json,random
from pathlib import Path
import chess,chess.engine

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline");p.add_argument("output");p.add_argument("candidates",nargs="+")
    p.add_argument("--count",type=int,default=32);a=p.parse_args()
    rng=random.Random(9009);boards=[chess.Board(f) for f in (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "7k/8/8/5pPK/8/8/8/8 w - f6 0 1",
        "7k/P7/8/8/8/8/8/7K w - - 0 1",
        "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1",
        "r5k1/1p3p1p/6p1/p2p4/P1nP2P1/1PP2Pnq/2Q3N1/2B1R1K1 b - - 0 32",
        "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1")]
    for _ in range(a.count):
        b=chess.Board()
        for _ in range(rng.randint(5,100)):
            if b.is_game_over(claim_draw=True):break
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over(claim_draw=True):boards.append(b)
    output={"baseline_sha256":digest(a.baseline),"candidates":{},"positions":len(boards),"cases":[]}
    with contextlib.ExitStack() as stack:
        engines=[stack.enter_context(chess.engine.SimpleEngine.popen_uci(f,timeout=60)) for f in [a.baseline,*a.candidates]]
        for e in engines:e.configure({"Hash":16,"Move Overhead":0})
        for i,b in enumerate(boards):
            n=15000 if i%5==0 else 6000
            data=[]
            for e in engines:
                v=e.analyse(b,chess.engine.Limit(nodes=n),game=object(),info=chess.engine.INFO_ALL)
                assert v["pv"][0] in b.legal_moves
                data.append(dict(depth=v["depth"],nodes=v["nodes"],score=str(v["score"].pov(b.turn)),pv=[mv.uci() for mv in v["pv"]]))
            assert all(x==data[0] for x in data), (i,b.fen(),data)
            output["cases"].append(dict(fen=b.fen(),nodes=n,result=data[0]))
        for f,e in zip(a.candidates,engines[1:]):
            for fen in ("7k/6Q1/6K1/8/8/8/8/8 b - - 100 51","7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"):
                b=chess.Board(fen);x=e.play(b,chess.engine.Limit(nodes=2000),game=object())
                assert not x.move or x.move==chess.Move.null(),(f,fen,x)
            b=chess.Board()
            for m in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8".split():b.push_uci(m)
            assert b.can_claim_threefold_repetition()
            v=e.play(b,chess.engine.Limit(nodes=2000),game=object())
            assert v.move in b.legal_moves
            output["candidates"][Path(f).name]=dict(sha256=digest(f),matched=len(boards),terminal_cases=2,repetition_fallback=True)
    with open(a.output,"x") as f:json.dump(output,f,indent=2)
    print(f"Exact depth, nodes, score and PV equality in {len(boards)} positions for all {len(a.candidates)} candidates.")
if __name__=="__main__":main()
