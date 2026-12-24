#!/usr/bin/env python3
"""Replay one selected real loss; this is a diagnostic, not a blind test."""
import argparse, json, subprocess
import chess, chess.engine

FEN="r5k1/1p3p1p/6p1/p2p4/P1nP2P1/1PP2Pnq/2Q3N1/2B1R1K1 b - - 0 32"
MOVES=("c4d6","f7f5","c4b6")
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("meepo");p.add_argument("stockfish");p.add_argument("output")
a=p.parse_args();root=chess.Board(FEN);out={"fen":FEN,"static_from_black":{},"searches":[]}
for m in MOVES:
 b=root.copy();b.push_uci(m)
 out["static_from_black"][m]=-int(subprocess.check_output([a.meepo,"pretrained-score"],input=b.fen()+"\n",text=True))
for path in (a.meepo,a.stockfish):
 with chess.engine.SimpleEngine.popen_uci(path,timeout=60) as e:
  e.configure({k:v for k,v in {"Hash":16,"Threads":1,"Skill Level":20,"UCI_LimitStrength":False}.items() if k in e.options})
  for m in MOVES:
   b=root.copy();b.push_uci(m)
   for n in (100000,500000):
    if "Clear Hash" in e.options:e.configure({"Clear Hash":None})
    x=e.analyse(b,chess.engine.Limit(nodes=n),game=object(),info=chess.engine.INFO_ALL)
    out["searches"].append({"engine":e.id["name"],"root_move":m,"nodes":n,"depth":x.get("depth"),"score_black":str(x["score"].black()),"continuation":b.variation_san(x["pv"][:6])})
with open(a.output,"x",encoding="utf-8") as f:json.dump(out,f,indent=2)
