#!/usr/bin/env python3
"""Cross-check fastchess reports and PGN replay with independent python-chess."""
import collections
import csv
import re
import sys
from pathlib import Path

import chess
import chess.pgn


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root, stage, openings):
    meepo = f"Meepo-stage{stage}"
    finish = re.compile(r"^Finished game (\d+) \((.*?) vs (.*?)\): (\S+) \{(.*?)\}$")
    log = (root / f"stage{stage}.log").read_text(encoding="utf-8")
    completed = [finish.fullmatch(line).groups() for line in log.splitlines() if finish.fullmatch(line)]
    require(len(completed) == 8 and "Finished match" in log, f"stage {stage}: incomplete match")
    rows = []
    with (root / f"stage{stage}.pgn").open(encoding="utf-8") as pgn:
        while game := chess.pgn.read_game(pgn):
            idx = len(rows) + 1
            require(idx <= 8 and not game.errors, f"stage {stage} game {idx}: invalid PGN")
            num, white, black, result, reason = completed[idx - 1]
            require(int(num) == idx and game.headers["Round"] == str((idx + 1) // 2), f"stage {stage}: round mismatch")
            require((white, black, result) == tuple(game.headers[k] for k in ("White", "Black", "Result")), f"stage {stage} game {idx}: PGN/log disagreement")
            expected = (meepo, "Stockfish19") if idx % 2 else ("Stockfish19", meepo)
            require((white, black) == expected, f"stage {stage} game {idx}: color-pair mismatch")
            root_board = game.board()
            root_epd = root_board.epd(en_passant="fen")
            require(root_epd == openings[(idx - 1) // 2], f"stage {stage} game {idx}: opening mismatch")
            require(game.headers["TimeControl"] == "2+0.02", f"stage {stage} game {idx}: time control mismatch")
            plies = 0
            for mv in game.mainline_moves():
                require(mv in root_board.legal_moves, f"stage {stage} game {idx} ply {plies}: illegal move {mv}")
                root_board.push(mv)
                plies += 1
            require(plies == int(game.headers["PlyCount"]), f"stage {stage} game {idx}: ply count mismatch")
            final_outcome = root_board.outcome(claim_draw=True)
            terminal = final_outcome.termination.name if final_outcome else "NONTERMINAL"
            reason_lower = reason.lower()
            timeout = "time" in reason_lower and not ("50" in reason or "75" in reason)
            forfeit = timeout or any(term in reason_lower for term in ("forfeit", "crash", "disconnect", "illegal", "stalled", "error"))
            if "mates" in reason_lower:
                require(root_board.is_checkmate() and final_outcome.result() == result, f"stage {stage} game {idx}: not the claimed checkmate")
            elif not forfeit and final_outcome:
                require(final_outcome.result() == result, f"stage {stage} game {idx}: wrong terminal result")
            meepo_side = "White" if white == meepo else "Black"
            require(result in ("1-0", "0-1", "1/2-1/2"), f"stage {stage} game {idx}: missing result")
            meepo_outcome = "D" if result == "1/2-1/2" else "W" if (result == "1-0") == (meepo_side == "White") else "L"
            rows.append((stage, idx, (idx + 1) // 2, meepo_side, result, meepo_outcome, plies, reason, terminal, int(forfeit), int(timeout)))
    require(len(rows) == 8, f"stage {stage}: incomplete PGN")
    return rows


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit("Usage: verify-paired-pgn.py STAGE3_EVIDENCE_DIRECTORY [QUALIFIED_STAGE4_EVIDENCE_DIRECTORY]")
    root = Path(sys.argv[1])
    stage4_root = Path(sys.argv[2]) if len(sys.argv) == 3 else root
    book = (root / "openings.epd").read_bytes()
    require(book == (stage4_root / "openings.epd").read_bytes(), "opening book changed between runs")
    def digest(directory, name):
        pattern = rf"^([0-9a-f]{{64}})  {re.escape(name)}$"
        hashes = re.findall(pattern, (directory / "settings.txt").read_text(), re.MULTILINE)
        require(len(hashes) == 1, f"missing or ambiguous digest for {name}")
        return hashes[0]
    for binary in ("stockfish19", "fastchess", "meepo-stage3", "openings.epd"):
        require(digest(root, binary) == digest(stage4_root, binary), f"{binary} changed between runs")
    openings = [chess.Board(line).epd(en_passant="fen") for line in book.decode().splitlines() if line.strip()]
    require(len(openings) == len(set(openings)) == 4, "expected four distinct openings")
    all_rows = []
    print(f"Independent python-chess {chess.__version__}: legal PGN replay, 4 same roots x 2 swapped colors per build, two complete matches.")
    for stage in (3, 4):
        rows = verify(root if stage == 3 else stage4_root, stage, openings)
        all_rows.extend(rows)
        results = collections.Counter(row[5] for row in rows)
        reasons = collections.Counter(row[7] for row in rows)
        print(f"Stage{stage} vs Stockfish19: {results['W']}W/{results['D']}D/{results['L']}L; {sum(row[9] for row in rows)} forfeits; {sum(row[10] for row in rows)} timeouts; {sum(row[6] for row in rows)} legal plies.")
        print("  Ending reasons: " + "; ".join(f"{reason}: {count}" for reason, count in sorted(reasons.items())))
    with (stage4_root / "per-game.tsv").open("w", encoding="utf-8", newline="") as table:
        writer = csv.writer(table, delimiter="\t", lineterminator="\n")
        writer.writerow(("stage", "game", "opening_1based", "meepo_color", "pgn_result", "meepo_outcome", "plies", "runner_reason", "python_chess_final_status", "forfeit", "timeout"))
        writer.writerows(all_rows)
    print("This is a bounded smoke comparison, not an Elo estimate or promotion test.")


if __name__ == "__main__":
    main()
