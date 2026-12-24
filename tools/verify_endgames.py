#!/usr/bin/env python3
"""Reproducible bare-king conversion test; optional python-chess dependency."""
import argparse
import random
import chess
import chess.engine

MATERIAL = {
    "KQK": [chess.QUEEN],
    "KRK": [chess.ROOK],
    "KBBK": [chess.BISHOP, chess.BISHOP],
    "KBNK": [chess.BISHOP, chess.KNIGHT],
}


def positions(count, seed):
    rng = random.Random(seed)
    for name, extra in MATERIAL.items():
        for i in range(count):
            strong = chess.WHITE if i % 2 == 0 else chess.BLACK
            while True:
                board = chess.Board(None)
                squares = rng.sample(range(64), 2 + len(extra))
                for square, piece, side in zip(squares, [chess.KING, chess.KING] + extra,
                                               [strong, not strong] + [strong] * len(extra)):
                    board.set_piece_at(square, chess.Piece(piece, side))
                board.turn = strong
                if board.is_valid() and not board.is_game_over(claim_draw=True):
                    yield name, board
                    break


def run(engine, defender, start, nodes):
    board = start.copy()
    strong = start.turn
    game = object()
    budget = chess.engine.Limit(nodes=nodes)
    while board.ply() < 100 and not board.is_game_over(claim_draw=True):
        player = engine if board.turn == strong else defender
        move = player.play(board, budget, game=game).move
        assert move in board.legal_moves, (board.fen(), move)
        board.push(move)
    outcome = board.outcome(claim_draw=True)
    return (outcome is not None and outcome.winner == strong and board.is_checkmate()), board.ply()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate")
    p.add_argument("reference")
    p.add_argument("--nodes", type=int, default=4000)
    p.add_argument("--count", type=int, default=4, help="positions per material class")
    p.add_argument("--seed", type=int, default=2401)
    a = p.parse_args()
    if a.nodes < 1 or a.count < 1:
        p.error("positive node budget and count required")
    counts = {name: [0, 0] for name in MATERIAL}
    with chess.engine.SimpleEngine.popen_uci(a.candidate) as candidate, \
         chess.engine.SimpleEngine.popen_uci(a.reference) as baseline, \
         chess.engine.SimpleEngine.popen_uci(a.reference) as defender:
        for engine in (candidate, baseline, defender):
            engine.configure({"Hash": 16})
        for name, board in positions(a.count, a.seed):
            base = run(baseline, defender, board, a.nodes)
            cand = run(candidate, defender, board, a.nodes)
            counts[name][0] += int(base[0])
            counts[name][1] += int(cand[0])
            print(f"{name} {board.fen()} | baseline {base} candidate {cand}", flush=True)
    print("Checkmates baseline / candidate:")
    for name, scores in counts.items():
        print(f"{name}: {scores[0]}/{a.count} vs {scores[1]}/{a.count}", flush=True)

if __name__ == "__main__":
    main()
