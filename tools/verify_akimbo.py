#!/usr/bin/env python3
"""Compare Meepo's cached inference against a separately built MIT Akimbo 1.0.0."""
import argparse, random, re, subprocess
import chess

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("meepo");p.add_argument("akimbo");p.add_argument("--count",type=int,default=256);p.add_argument("--seed",type=int,default=61025)
    a=p.parse_args()
    if a.count<1:p.error("count must be positive")
    rng=random.Random(a.seed)
    fens=["r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1","7k/8/8/3pP3/8/8/8/7K w - d6 0 1","7k/P7/8/8/8/8/8/7K w - - 0 1"]
    while len(fens)<a.count:
        b=chess.Board()
        for _ in range(rng.randint(2,110)):
            if b.is_game_over():break
            b.push(rng.choice(list(b.legal_moves)))
            if rng.randrange(5)==0 and len(fens)<a.count:fens.append(b.fen(en_passant="fen"))
    fens=fens[:a.count]
    raw=subprocess.run([a.akimbo],input="".join("position fen "+s+"\neval\n" for s in fens)+"quit\n",capture_output=True,text=True,check=True).stdout
    ref=[int(x) for x in re.findall(r"^eval: (-?\d+)cp$",raw,re.M)]
    own=list(map(int,subprocess.run([a.meepo,"pretrained-score"],input="\n".join(fens)+"\n",capture_output=True,text=True,check=True).stdout.splitlines()))
    if len(own)!=len(ref) or len(own)!=len(fens):raise ValueError((len(own),len(ref),len(fens)))
    for f,x,y in zip(fens,own,ref):
        if x!=y:raise ValueError((f,x,y))
    print(f"Exact {len(own)}/{len(ref)} side-to-move integer evaluations, seed {a.seed}.")

if __name__=="__main__":main()
