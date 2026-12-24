#!/usr/bin/env python3
"""Optional independent checks. pip install python-chess==1.999 (test only)."""
import argparse
import random
import re
import subprocess
import chess
import chess.engine


def perft(board, depth):
    if depth == 1:
        return board.legal_moves.count()
    n = 0
    for move in list(board.legal_moves):
        board.push(move)
        n += perft(board, depth - 1)
        board.pop()
    return n


def compare_positions(binary, count):
    rng = random.Random(2401)
    leaves = 0
    for i in range(count):
        board = chess.Board()
        for _ in range(rng.randrange(0, 95)):
            if board.is_game_over(claim_draw=True):
                break
            board.push(rng.choice(list(board.legal_moves)))
        depth = 3 if i % 8 == 0 else 2
        expected = perft(board, depth)
        data = subprocess.check_output(
            [binary, "perft", str(depth), board.fen(en_passant="fen")], text=True
        )
        got = int(re.search(r"nodes (\d+)", data).group(1))
        assert expected == got, (i, board.fen(), depth, expected, got)
        leaves += got
    print(f"Matched {count} seeded legal positions, {leaves} leaf nodes", flush=True)


def matches(binary, reference, nodes, movetime_ms, openings):
    # Four games are a sanity test, not enough to infer Elo or strength parity.
    starts = ["e2e4 e7e5 g1f3 b8c6", "d2d4 d7d5 c2c4 e7e6"]
    if openings:
        with open(openings, encoding="utf-8") as f:
            starts = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    wins = draws = losses = unfinished = 0
    limit = chess.engine.Limit(time=movetime_ms / 1000) if movetime_ms else chess.engine.Limit(nodes=nodes)
    with chess.engine.SimpleEngine.popen_uci(binary) as meepo, chess.engine.SimpleEngine.popen_uci(reference) as other:
        print("Reference:", other.id.get("name"), flush=True)
        for eng in (meepo, other):
            options = {k: v for k, v in (("Threads", 1), ("Hash", 16), ("Move Overhead", 0)) if k in eng.options}
            eng.configure(options)
        for opening in starts:
            for meepo_color in (chess.WHITE, chess.BLACK):
                board = chess.Board()
                game = object()
                for move in opening.split():
                    board.push_uci(move)
                while board.ply() < 300 and not board.is_game_over(claim_draw=True):
                    player = meepo if board.turn == meepo_color else other
                    answer = player.play(board, limit, game=game)
                    assert answer.move in board.legal_moves, (board.fen(), answer.move)
                    board.push(answer.move)
                result = board.result(claim_draw=True)
                outcome = board.outcome(claim_draw=True)
                if outcome is None:
                    unfinished += 1
                elif outcome.winner is None:
                    draws += 1
                elif outcome.winner == meepo_color:
                    wins += 1
                else:
                    losses += 1
                print(f"Meepo {'White' if meepo_color else 'Black'}, {opening}: {result} ({board.ply()} plies)", flush=True)

    print(f"Meepo W/D/L: {wins}/{draws}/{losses}; unfinished: {unfinished}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary")
    p.add_argument("--reference", help="optional path to a Stockfish binary")
    p.add_argument("--positions", type=int, default=64)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--nodes", type=int, default=1500)
    budget.add_argument("--movetime-ms", type=int, help="use fixed milliseconds per move instead of nodes")
    p.add_argument("--openings", help="optional UTF-8 file: one whitespace-separated UCI move sequence per line")
    a = p.parse_args()
    if a.nodes < 1 or (a.movetime_ms is not None and a.movetime_ms < 1) or a.positions < 0:
        p.error("positive move budget and nonnegative position count required")
    compare_positions(a.binary, a.positions)
    if a.reference:
        matches(a.binary, a.reference, a.nodes, a.movetime_ms, a.openings)
