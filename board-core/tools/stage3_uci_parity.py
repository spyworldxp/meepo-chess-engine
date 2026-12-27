#!/usr/bin/env python3
"""Compare scores at the same full search depth, not the identity of tied best moves.
This is a search regression test against a supplied Stage 2 executable, not a match."""
from argparse import ArgumentParser
from pathlib import Path
from random import Random
import chess
import chess.engine

def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("stage2", type=Path)
    ap.add_argument("stage3", type=Path)
    ap.add_argument("--pvs-only", action="store_true", help="second executable is Stage 4: compare PVS to plain full-window Stage 3, with selective features disabled")
    args = ap.parse_args()
    rng = Random(0x533350)
    boards = []
    seen = set()
    while len(boards) < 40:
        b = chess.Board()
        for _ in range(rng.randint(1, 10 if len(boards) < 8 else 75)):
            if b.is_game_over(claim_draw=True):
                break
            b.push(rng.choice(sorted(b.legal_moves, key=lambda m: m.uci())))
        if not b.is_game_over(claim_draw=True) and b.fen() not in seen:
            seen.add(b.fen())
            boards.append(b)
    with chess.engine.SimpleEngine.popen_uci(str(args.stage2.resolve())) as control, \
         chess.engine.SimpleEngine.popen_uci(str(args.stage3.resolve())) as candidate:
        candidate.configure({"Hash": 2, "UseTT": True, "MoveOrdering": True})
        if args.pvs_only:
            candidate.configure({"PVS":True,"CheckExtension":False,"NullMove":False,"LMR":False})
        for q, selected in [(False, boards), (True, boards[:8])]:
            for e in (control, candidate):
                e.configure({"Quiescence": q})
            for b in selected:
                results = [e.play(b, chess.engine.Limit(depth=2), info=chess.engine.INFO_ALL) for e in (control,candidate)]
                for r in results:
                    assert r.info["depth"] == 2 and r.move in b.legal_moves, (b.fen(), r)
                assert results[0].info["score"] == results[1].info["score"], (b.fen(), results)
            print(f"seed=0x533350 depth=2 quiescence={q}: {len(selected)}/{len(selected)} equal scores and legal best moves")

if __name__ == "__main__":
    main()
