#!/usr/bin/env python3
"""Independent, seeded protocol/legality smoke. Does not play matches or rate strength."""
from argparse import ArgumentParser
from pathlib import Path
from random import Random

import chess
import chess.engine


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("engine", type=Path)
    args.add_argument("--positions", type=int, default=64)
    args.add_argument("--seed", type=lambda x: int(x, 0), default=0x53544732)
    args.add_argument("--threads", type=int, help="Set a supported UCI Threads count")
    args.add_argument("--nnue", choices=["true","false"], help="Select supported UCI UseNNUE setting")
    opt = args.parse_args()
    if opt.positions < 1:
        args.error("--positions must be positive")
    rng = Random(opt.seed)
    seen = set()
    terminal = 0
    with chess.engine.SimpleEngine.popen_uci(str(opt.engine.resolve()), timeout=10.0) as engine:
        if opt.threads is not None:
            engine.configure({"Threads": opt.threads})
        if opt.nnue is not None:
            engine.configure({"UseNNUE": opt.nnue == "true"})
        engine.ping()
        while len(seen) < opt.positions:
            b = chess.Board()
            for _ in range(rng.randint(1, 100)):
                if b.is_game_over(claim_draw=True):
                    break
                b.push(rng.choice(sorted(b.legal_moves, key=lambda m: m.uci())))
            if b.is_game_over(claim_draw=True) or b.fen() in seen:
                continue
            seen.add(b.fen())
            result = engine.play(b, chess.engine.Limit(nodes=256), info=chess.engine.INFO_BASIC)
            assert result.move in b.legal_moves, (b.fen(), result.move)
            assert 0 < result.info["nodes"] <= 256, result.info
        for fen in ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"):
            b = chess.Board(fen)
            assert not any(b.legal_moves)
            result = engine.play(b, chess.engine.Limit(depth=1))
            assert not result.move, (fen, result.move)
            terminal += 1
    print(f"python-chess {chess.__version__}; seed={opt.seed:#x}; legal replies={len(seen)}/{opt.positions}; terminal no-move replies={terminal}/2; node budget=256")


if __name__ == "__main__":
    main()
