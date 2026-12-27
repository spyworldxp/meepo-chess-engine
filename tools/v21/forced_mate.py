#!/usr/bin/env python3
"""Independent legal forced-mate certificate and single-position engine audit.

Requires python-chess. No matches, data fitting, evaluation-based pruning,
engine-derived mate proofs, or engine changes. Replay of the mate certificate
quantifies every defender choice. Each requested UCI run uses a fresh process.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import chess
import chess.engine

FEN = "r4rk1/4b1p1/bq2p3/1pppR1PQ/p7/2PP2P1/PP3PB1/R5K1 b - - 0 22"
BAD_MOVE = "a8a7"
BUDGETS = [16000, 64000, 256000, 1000000]


def solve(board, attacker, plies):
    """Complete finite-horizon AND/OR tree proof, with legal draws respected."""
    visited = 0

    def find(n):
        nonlocal visited
        visited += 1
        if board.is_checkmate():
            return {"checkmate": True} if board.turn != attacker else None
        if n == 0 or board.is_game_over(claim_draw=True):
            return None
        moves = sorted(board.legal_moves, key=lambda m: (not board.gives_check(m), m.uci()))
        if board.turn == attacker:
            for m in moves:
                san = board.san(m)
                board.push(m)
                result = find(n - 1)
                board.pop()
                if result is not None:
                    return {san: result}
            return None
        result = {}
        for m in moves:
            san = board.san(m)
            board.push(m)
            branch = find(n - 1)
            board.pop()
            if branch is None:
                return None
            result[san] = branch
        return result

    return find(plies), visited


def verify(board, attacker, tree, remaining):
    """Separate proof-certificate checker: attacker needs one legal move,
    defender needs the complete legal move set; all leaves must be checkmate."""
    if board.is_checkmate():
        assert board.turn != attacker and tree == {"checkmate": True}
        return 1
    assert remaining > 0 and not board.is_game_over(claim_draw=True)
    moves = {board.san(m): m for m in board.legal_moves}
    if board.turn == attacker:
        assert len(tree) == 1 and set(tree) <= set(moves)
    else:
        assert tree.keys() == moves.keys()
    leaves = 0
    for san, branch in tree.items():
        board.push(moves[san])
        leaves += verify(board, attacker, branch, remaining - 1)
        board.pop()
    return leaves


def probe(binary, board, budget):
    with chess.engine.SimpleEngine.popen_uci(binary) as eng:
        options = {"Hash": 16}
        if "Threads" in eng.options:
            options["Threads"] = 1
        if "Skill Level" in eng.options:
            options["Skill Level"] = 20
        if "UCI_LimitStrength" in eng.options:
            options["UCI_LimitStrength"] = False
        eng.configure(options)
        start = time.monotonic()
        info = eng.analyse(board, chess.engine.Limit(nodes=budget))
        wall = round(time.monotonic() - start, 6)
        pv = info["pv"]
        assert pv and pv[0] in board.legal_moves
        replay = board.copy()
        san = []
        for move in pv:
            assert move in replay.legal_moves
            san.append(replay.san(move))
            replay.push(move)
        score = info["score"].pov(board.turn)
        return {
            "id": eng.id,
            "requested_nodes": budget,
            "actual_reported_nodes": info.get("nodes"),
            "depth": info.get("depth"),
            "score_side_to_move": {"cp": score.score(), "mate": score.mate()},
            "bestmove_uci": pv[0].uci(), "bestmove_san": san[0],
            "pv_uci": [m.uci() for m in pv], "pv_san": san,
            "engine_time_seconds": info.get("time"), "wall_seconds": wall,
        }


def sha(binary):
    with open(binary, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stable", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--stockfish", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    board = chess.Board(FEN)
    after = board.copy()
    m = chess.Move.from_uci(BAD_MOVE)
    assert m in board.legal_moves
    bad_san = board.san(m)
    after.push(m)
    attacker = after.turn
    result = {
        "scope": "Single historical V20 loss diagnostic; not an independent strength panel",
        "fen": FEN,
        "bad_move": BAD_MOVE,
        "bad_move_san": bad_san,
        "history_note": "Analysis assumes the supplied FEN as the root; earlier move history is not supplied. Draw claims in all enumerated continuations are legal python-chess claims.",
        "chess_version": chess.__version__,
        "proof": [],
        "engine_probes": {},
    }
    for n in [1, 3, 5]:
        tree, visited = solve(after, attacker, n)
        row = {"plies": n, "visited": visited, "exists": tree is not None}
        if tree is not None:
            row.update(tree=tree, verified_checkmate_leaves=verify(after, attacker, tree, n))
        result["proof"].append(row)
    assert [r["exists"] for r in result["proof"]] == [False, False, True]
    attack_tree = result["proof"][-1]["tree"]
    assert "g6" in attack_tree
    immediate = sum(1 for b in attack_tree["g6"].values()
                    if b == {"Qh7#": {"checkmate": True}})
    total = len(attack_tree["g6"])
    result["defensive_branches"] = {
        "after_g6": total,
        "permitting_mate_on_second_white_turn": immediate,
        "requiring_third_white_turn_for_certificate": total - immediate,
    }
    print(json.dumps({"defensive_branches": result["defensive_branches"]}), flush=True)
    for name, binary in [("stable", args.stable), ("candidate", args.candidate), ("stockfish19", args.stockfish)]:
        probe_record = {"sha256": sha(binary), "budgets": [ ]}
        result["engine_probes"][name] = probe_record
        for budget in BUDGETS:
            row = probe(binary, board, budget)
            probe_record["budgets"].append(row)
            print(name, budget, row["depth"], row["bestmove_san"], row["score_side_to_move"], flush=True)
    tested = {
        row["bestmove_uci"] for entry in result["engine_probes"].values()
        for row in entry["budgets"]
    } - {BAD_MOVE}
    alternatives = []
    for uci in sorted(tested):
        m = chess.Move.from_uci(uci)
        san = board.san(m)
        board.push(m)
        tree, visited = solve(board, board.turn, 5)
        alternatives.append({
            "move_san": san, "move_uci": uci,
            "forced_white_mate_within_three_moves": tree is not None,
            "visited": visited,
        })
        board.pop()
    result["alternatives"] = alternatives
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
