#!/usr/bin/env python3
"""Optional independent checks. pip install python-chess==1.999 (test only)."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import statistics
import time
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


def digest(binary):
    path = shutil.which(binary) or binary
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matches(binary, reference, nodes, movetime_ms, openings, report=None, candidate_options=None, reference_options=None):
    # Four games are a sanity test, not enough to infer Elo or strength parity.
    starts = ["e2e4 e7e5 g1f3 b8c6", "d2d4 d7d5 c2c4 e7e6"]
    if openings:
        with open(openings, encoding="utf-8") as f:
            starts = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    if not starts:
        raise ValueError("no opening lines")
    for opening in starts:
        check = chess.Board()
        for move in opening.split():
            check.push_uci(move)
        if check.is_game_over(claim_draw=True):
            raise ValueError(f"terminal opening: {opening}")
    records = []
    wins = draws = losses = unfinished = 0
    limit = chess.engine.Limit(time=movetime_ms / 1000) if movetime_ms else chess.engine.Limit(nodes=nodes)
    with chess.engine.SimpleEngine.popen_uci(binary, timeout=60) as meepo, chess.engine.SimpleEngine.popen_uci(reference, timeout=60) as other:
        print("Candidate:", meepo.id.get("name"), digest(binary), flush=True)
        print("Reference:", other.id.get("name"), digest(reference), flush=True)
        for eng in (meepo, other):
            options = {k: v for k, v in (("Threads", 1), ("Hash", 16), ("Move Overhead", 0), ("Skill Level", 20), ("UCI_LimitStrength", False)) if k in eng.options}
            eng.configure(options)
        # Only allow policy variations here: thread/hash/skill/time fairness
        # are invariant, and no weaker Stockfish setting can be inserted.
        for eng,extra in ((meepo,candidate_options),(other,reference_options)):
            if extra:
                assert set(extra)<= {"Root Policy","Search Refinement"}, "unsupported experimental option"
                eng.configure(extra)
        for opening in starts:
            for meepo_color in (chess.WHITE, chess.BLACK):
                board = chess.Board()
                game = object()
                stats = [[], []]
                clock = time.monotonic()
                played = []
                for move in opening.split():
                    board.push_uci(move)
                while board.ply() < 300 and not board.is_game_over(claim_draw=True):
                    player = meepo if board.turn == meepo_color else other
                    started = time.monotonic()
                    answer = player.play(board, limit, game=game, info=chess.engine.INFO_BASIC)
                    ms = 1000 * (time.monotonic() - started)
                    is_candidate = board.turn == meepo_color
                    stats[0 if is_candidate else 1].append({
                        "depth": answer.info.get("depth"), "nodes": answer.info.get("nodes"),
                        "response_ms": ms})
                    played.append(answer.move.uci())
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
                records.append({
                    "opening": opening, "candidate_color": "white" if meepo_color else "black",
                    "result": result, "candidate_score": None if outcome is None else
                        (0.5 if outcome.winner is None else int(outcome.winner == meepo_color)),
                    "plies": board.ply(), "elapsed_s": time.monotonic() - clock,
                    "moves": played, "candidate": stats[0], "reference": stats[1]})
                print(f"Meepo {'White' if meepo_color else 'Black'}, {opening}: {result} ({board.ply()} plies)", flush=True)

    for side in ("candidate", "reference"):
        samples = [m for r in records for m in r[side]]
        depths = [m["depth"] for m in samples if m["depth"] is not None]
        times = [m["response_ms"] for m in samples]
        print(f"{side}: median completed depth {statistics.median(depths) if depths else 'n/a'}, "
              f"median response {statistics.median(times):.2f} ms", flush=True)
    if report:
        payload = {"candidate_sha256": digest(binary), "reference_sha256": digest(reference),
                   "nodes_per_move": None if movetime_ms else nodes, "ms_per_move": movetime_ms,
                   "thread_setting": 1, "hash_mib": 16, "wins": wins, "draws": draws,
                   "losses": losses, "unfinished": unfinished, "games": records,
                   "candidate_options":candidate_options or {},"reference_options":reference_options or {}}
        with open(report, "x", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    print(f"Meepo W/D/L: {wins}/{draws}/{losses}; unfinished: {unfinished}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary")
    p.add_argument("--reference", help="path to reference UCI binary (e.g. previous Meepo release or Stockfish)")
    p.add_argument("--positions", type=int, default=64)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--nodes", type=int, default=1500)
    budget.add_argument("--movetime-ms", type=int, help="use fixed milliseconds per move instead of nodes")
    p.add_argument("--openings", help="optional UTF-8 file: one whitespace-separated UCI move sequence per line")
    p.add_argument("--report", help="create a new JSON report with executable digests and each move")
    a = p.parse_args()
    if a.nodes < 1 or (a.movetime_ms is not None and a.movetime_ms < 1) or a.positions < 0:
        p.error("positive move budget and nonnegative position count required")
    compare_positions(a.binary, a.positions)
    if a.reference:
        matches(a.binary, a.reference, a.nodes, a.movetime_ms, a.openings, a.report)
