"""Compare independent file evaluator with separate compiled Rust executable."""
import argparse, json, random, subprocess, sys
from pathlib import Path
import chess
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"training"))
from reference import Reference
ap=argparse.ArgumentParser(); ap.add_argument("executable",type=Path); ap.add_argument("network",type=Path); ap.add_argument("--mode",choices=["nnue"],help="Explicit Stage 6 evaluator selection"); args=ap.parse_args()
r=random.Random(0x1b37bffa); ref=Reference(args.network)
fens=[row["fen"] for row in json.loads(Path(__file__).with_name("arena").joinpath("panel.json").read_bytes())["openings"]]
for game in range(64):
    b=chess.Board()
    for ply in range(80):
        ms=sorted(b.legal_moves,key=lambda m:m.uci())
        if not ms: break
        b.push(r.choice(ms))
        if ply%7==1: fens.append(b.fen())
for fen in fens:
    actual=int(subprocess.check_output([str(args.executable.resolve()),"eval", *([args.mode] if args.mode else []), fen]))
    expected=ref.evaluate(fen)
    assert actual==expected,(fen,actual,expected)
print(f"Integer parity: {len(fens)}/{len(fens)} Rust results matched the independent Python decoder exactly.")
