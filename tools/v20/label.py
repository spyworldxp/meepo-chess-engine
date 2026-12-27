#!/usr/bin/env python3
"""Independently label complete, opening-paired PGNs using full-strength SF19.

python-chess==1.999/chess==1.11.2. No weights, match result supervision, or
evaluation-panel openings are consumed. The canonical-position firewall ignores
clock counters and includes vertical reflection plus color reversal.
"""
import argparse
from collections import Counter, defaultdict
import concurrent.futures as futures
import gzip
import hashlib
import json
from multiprocessing import util as mp_util
import os
from pathlib import Path
import random
import time

import chess
import chess.engine
import chess.pgn

SEED = 2026122720
EXPECTED = 200
NODES = 32000
PHASES = ("early", "middle", "late")
SPLITS = ("train", "validation", "test")


def split_for(opening):
    assert 0 <= opening < 100
    return "train" if opening < 80 else "validation" if opening < 90 else "test"


def canonical(board):
    a = ' '.join(board.fen().split()[:4])
    b = ' '.join(board.mirror().fen().split()[:4])
    return min(a, b)


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_game(path):
    with path.open(encoding='utf-8') as f:
        game = chess.pgn.read_game(f)
        assert game is not None and not game.errors, path
        assert chess.pgn.read_game(f) is None, ("more than one game", path)
    assert game.board() == chess.Board(), ("non-start initial board", path)
    op = int(game.headers['OpeningID'])
    book_ply = int(game.headers['BookPly'])
    meepo_color_str = game.headers['MeepoColor'].lower()
    assert meepo_color_str in ('white', 'black')
    color = meepo_color_str == 'white'
    assert game.headers["White" if color else "Black"].startswith("Meepo stable")
    assert game.headers["Black" if color else "White"] == "Stockfish 19"
    assert game.headers["Skill"] == "20" and game.headers["LimitStrength"] == "false"
    assert game.headers["Threads"] == "1" and game.headers["HashMiB"] == "16"
    board = game.board()
    moves = list(game.mainline_moves())
    assert 0 < book_ply < len(moves), (path, book_ply, len(moves))
    for m in moves:
        assert m in board.legal_moves
        assert board.outcome(claim_draw=True) is None, ("move past terminal", path)
        board.push(m)
    out = board.outcome(claim_draw=True)
    assert out is not None and out.result() == game.headers['Result'], ("unfinished/invalid", path)
    return game, moves, op, book_ply, color


ENGINE = None


def close_engine():
    if ENGINE is not None:
        try:
            ENGINE.quit()
        finally:
            ENGINE.close()


def init_worker(binary):
    global ENGINE
    # Initializing one engine per worker avoids repeated model loading.
    ENGINE = chess.engine.SimpleEngine.popen_uci(binary, timeout=60)
    assert "Stockfish 19" in ENGINE.id.get("name", ""), ENGINE.id
    required = {"Threads": 1, "Hash": 16, "Skill Level": 20,
                "UCI_LimitStrength": False, "UCI_ShowWDL": True,
                "SyzygyPath": "<empty>"}
    for k in required:
        assert k in ENGINE.options, ("missing option", k)
    ENGINE.configure(required)
    mp_util.Finalize(None, close_engine, exitpriority=10)


def score(board, nodes, only=None):
    # A fresh game key forces ucinewgame/reset rather than carrying over
    # positions or TT results from the previously evaluated sibling.
    info = ENGINE.analyse(board, chess.engine.Limit(nodes=nodes),
                          game=object(), root_moves=only,
                          info=chess.engine.INFO_ALL)
    point = info['score'].pov(board.turn)
    cp = point.score(mate_score=30000)
    wdl = info['wdl'].pov(board.turn)
    pv = info['pv']
    assert pv and cp is not None and wdl.wins + wdl.draws + wdl.losses == 1000
    if only is not None:
        assert pv[0] in only
    replay = board.copy(stack=False)
    for move in pv:
        assert move in replay.legal_moves, (board.fen(), move)
        replay.push(move)
    return {"teacher_cp": cp, "teacher_mate": point.mate(),
            "teacher_wdl": [wdl.wins, wdl.draws, wdl.losses],
            "teacher_top_move": pv[0].uci(),
            "teacher_pv": [m.uci() for m in pv],
            "teacher_depth": info['depth'],
            "teacher_actual_nodes": info['nodes'],
            "teacher_requested_nodes": nodes}


def make_row(board, label, provenance):
    return {"fen": board.fen(), "canonical_position": canonical(board),
            "side_to_move": 'white' if board.turn else 'black',
            **provenance, **label}


def label_game(path_nodes):
    path_str, nodes = path_nodes
    path = Path(path_str)
    game, moves, op, book_ply, color = read_game(path)
    split = split_for(op)
    # Stratification by temporal thirds, by side to move, independently within
    # each game. Root selection depends only on legal game positions, not their
    # outcomes or teacher evaluations.
    board = game.board()
    pools = defaultdict(list)
    for ply, move in enumerate(moves):
        if ply >= book_ply:
            phase = min(2, 3 * (ply - book_ply) // (len(moves) - book_ply))
            # Retain move history to account for legal repetitions.
            pools[(phase, board.turn)].append((board.copy(), move))
        board.push(move)
    gid = int(path.stem[1:])
    rng = random.Random(SEED + gid)
    selected = []
    for phase in range(3):
        for turn in [chess.WHITE, chess.BLACK]:
            pool = pools[(phase, turn)]
            rng.shuffle(pool)
            # In undersized pools keep all available roots; do not fabricate.
            selected.extend((phase, b, m) for b, m in pool[:2])
    selected.sort(key=lambda pair: pair[1].ply())
    rows = []
    cf_pool = []
    meta = {"game_id": gid, "opening_id": op, "split": split,
            "meepo_color": 'white' if color else 'black'}
    for phase, b, actual in selected:
        evaluation = score(b, nodes)
        provenance = {**meta, "phase": PHASES[phase], "root_ply": b.ply(),
                      "kind": "trajectory_root", "actual_move": actual.uci(),
                      "quiet_actual": not b.is_capture(actual) and not actual.promotion and not b.gives_check(actual)}
        row = make_row(b, evaluation, provenance)
        rows.append(row)
        top = chess.Move.from_uci(evaluation['teacher_top_move'])
        quiet_top = not b.is_capture(top) and not top.promotion and not b.gives_check(top)
        # Select one counterfactual per game when feasible, targeting a
        # nonterminal, quiet Meepo choice when loss is not already overwhelming.
        if b.turn == color and actual != top and (quiet_top or provenance['quiet_actual']):
            actual_child, best_child = b.copy(), b.copy()
            actual_child.push(actual); best_child.push(top)
            if actual_child.outcome(claim_draw=True) or best_child.outcome(claim_draw=True):
                continue
            quality = (evaluation['teacher_mate'] is not None,
                       evaluation['teacher_cp'] < -350,
                       abs(evaluation['teacher_cp']), b.ply())
            cf_pool.append((quality, b, actual, top, row, actual_child, best_child))
    if cf_pool:
        _, b, actual, top, row, actual_child, best_child = min(cf_pool, key=lambda item: item[0])
        forced = score(b, nodes, [actual])
        row['forced_actual'] = forced
        row['estimated_actual_regret_cp'] = row['teacher_cp'] - forced['teacher_cp']
        # Distinct positions, independently labeled from their own STM POV.
        for kind, child, move in [('actual_child', actual_child, actual),
                                  ('teacher_child', best_child, top)]:
            evaluation = score(child, nodes)
            provenance = {**meta, "phase": row['phase'], "root_ply": b.ply(),
                          "kind": kind, "actual_move": actual.uci(), "child_move": move.uci(),
                          "parent_canonical": row['canonical_position'],
                          "parent_teacher_move": top.uci(),
                          "quiet_actual": row['quiet_actual']}
            rows.append(make_row(child, evaluation, provenance))
    return {"game_id": gid, "opening_id": op, "split": split, "meepo_color": meta['meepo_color'],
            "opening": ' '.join(m.uci() for m in moves[:book_ply]),
            "game_result": game.headers['Result'], "pg_sha256": sha_file(path),
            "rows": rows}


def audit_corpus(games):
    assert len(games) == EXPECTED
    assert {g['game_id'] for g in games} == set(range(EXPECTED))
    opening_games = defaultdict(list)
    for game in games:
        assert game['rows'], ("unrepresented game", game['game_id'])
        opening_games[game['opening_id']].append(game)
    assert set(opening_games) == set(range(100))
    keys = []
    for opening, rows in opening_games.items():
        assert len(rows) == 2 and {row['meepo_color'] for row in rows} == {'white', 'black'}
        assert len({row['opening'] for row in rows}) == 1
        assert {row['split'] for row in rows} == {split_for(opening)}
        board = chess.Board()
        for move in rows[0]['opening'].split():
            board.push_uci(move)
        keys.append(canonical(board))
    assert len(set(keys)) == 100, "canonical duplicate opening roots"


def publish(games, dataset, manifest, nodes, sf_sha):
    audit_corpus(games)
    all_rows = [row for game in games for row in game['rows']]
    by_pos = defaultdict(list)
    for row in all_rows:
        by_pos[row['canonical_position']].append(row)
    # Remove *every* member of any cross-split duplicate (not just holdout
    # members); this prevents accidental training on any held-out board or its
    # reflected color-swapped equivalent, including counterfactual children.
    rows = []
    contaminated = []
    within_removed = 0
    for key, group in sorted(by_pos.items()):
        if len({row['split'] for row in group}) != 1:
            contaminated.extend(group)
            continue
        # Favor CF root records with forced-move diagnostics, then children,
        # then routine trajectory rows. Deterministic tie-breaking.
        group.sort(key=lambda r: ("forced_actual" not in r,
                                  r['kind'] == 'trajectory_root',
                                  r['game_id'], r['root_ply'], r['kind']))
        rows.append(group[0]); within_removed += len(group) - 1
    rows.sort(key=lambda row: (SPLITS.index(row['split']), row['game_id'],
                              row['root_ply'], row['kind']))
    assert len({r['canonical_position'] for r in rows}) == len(rows)
    assert all(r['split'] == split_for(r['opening_id']) for r in rows)
    unique_game_counts = {s: len({r['game_id'] for r in rows if r['split'] == s}) for s in SPLITS}
    absent = sorted(set(range(EXPECTED)) - {r['game_id'] for r in rows})
    assert not absent, ("all examples deduped away from games", absent)
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with dataset.open('xb') as file:
        with gzip.GzipFile(filename='', mode='wb', mtime=0, fileobj=file) as f:
            for row in rows:
                f.write((json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode())
    per_split = {}
    for s in SPLITS:
        part = [r for r in rows if r['split'] == s]
        per_split[s] = {
            "games": unique_game_counts[s],
            "opening_ids": sorted({r['opening_id'] for r in part}),
            "examples": len(part),
            "phase_counts": Counter(r['phase'] for r in part),
            "stm_counts": Counter(r['side_to_move'] for r in part),
            "kind_counts": Counter(r['kind'] for r in part),
            "meepo_and_stm": Counter(r['meepo_color'] + "/" + r['side_to_move'] for r in part),
            "mate_score_examples": sum(r['teacher_mate'] is not None for r in part),
            "nonmate_abs_cp_le_1000": sum(r["teacher_mate"] is None and abs(r["teacher_cp"]) <= 1000 for r in part),
            "forced_quiet_diagnostics": sum('forced_actual' in r for r in part),
            "exactly_equal_position_duplicates": 0
        }
    summary = {
        "seed": SEED, "complete_games": len(games),
        "unique_canonical_openings": 100, "label_input_rows": len(all_rows),
        "label_output_rows": len(rows), "cross_split_duplicate_rows_removed": len(contaminated),
        "cross_split_duplicate_positions_removed": len({r['canonical_position'] for r in contaminated}),
        "within_split_duplicate_rows_removed": within_removed,
        "final_cross_split_shared_positions": 0,
        "final_games_not_represented": absent,
        "teacher": {"id": "official Stockfish 19", "sha256": sf_sha,
                    "requested_nodes": nodes, "Skill Level": 20, "UCI_LimitStrength": False,
                    "Threads": 1, "Hash": 16, "SyzygyPath": "<empty>", "UCI_ShowWDL": True,
                    "actual_total_nodes_including_forced_before_dedup":
                    sum(r['teacher_actual_nodes'] + r.get('forced_actual', {}).get('teacher_actual_nodes', 0)
                        for r in all_rows)},
        "sample": "up to two roots per temporal third/side/game; one optional quiet wrong-move diagnostic per game and two independently labeled nonterminal children",
        "pov": "side to move; WDL [win,draw,loss]/1000; mates use python-chess score(mate_score=30000) plus explicit teacher_mate",
        "provenance": [{k:v for k,v in g.items() if k != 'rows'} for g in games],
        "split": per_split, "dataset_sha256": sha_file(dataset),
    }
    with manifest.open('x') as f:
        json.dump(summary, f, indent=2, sort_keys=True); f.write('\n')
    print(json.dumps({k: v for k,v in summary.items() if k != 'provenance'}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pgn_dir", type=Path)
    p.add_argument("stockfish", type=Path)
    p.add_argument("dataset", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--scratch", required=True, type=Path)
    p.add_argument("--workers", type=int, choices=[1,2,3,4], default=2)
    p.add_argument("--nodes", type=int, default=NODES)
    p.add_argument("--cpus", help="single CPU affinity mask for the worker pool, e.g. 8,9")
    a = p.parse_args()
    assert a.nodes >= 32000
    if a.cpus:
        os.sched_setaffinity(0, set(map(int,a.cpus.split(','))))
    a.scratch.mkdir(parents=True, exist_ok=True)
    sf_sha = sha_file(a.stockfish)
    assert sf_sha == '0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19', ("unverified SF19 binary digest", sf_sha)
    paths = [a.pgn_dir / f"G{i:03}.pgn" for i in range(EXPECTED)]
    with futures.ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker,
                                     initargs=(str(a.stockfish.resolve()),)) as pool:
        pending = {}
        completed = {}
        while len(completed) < EXPECTED:
            # The runner publishes complete PGNs atomically. validate first,
            # then process newly arrived games concurrently with the runner.
            for i, path in enumerate(paths):
                if i in completed or i in pending or not path.exists():
                    continue
                cache = a.scratch/f"G{i:03}.json"
                if cache.exists():
                    result = json.loads(cache.read_text())
                    assert result['pg_sha256'] == sha_file(path), ("PGN changed", path)
                    assert all(r['teacher_requested_nodes']==a.nodes for r in result['rows'])
                    completed[i] = result
                elif len(pending) < a.workers * 2:
                    pending[i] = pool.submit(label_game, (str(path), a.nodes))
            done = [i for i, future in pending.items() if future.done()]
            for i in done:
                result = pending.pop(i).result()
                assert result['game_id'] == i
                cache = a.scratch/f"G{i:03}.json"
                temp = cache.with_suffix('.tmp')
                with temp.open('w') as f: json.dump(result, f)
                temp.replace(cache)
                completed[i] = result
                print(f"labeled {len(completed)}/{EXPECTED} games; G{i:03} ({len(result['rows'])} rows)", flush=True)
            if len(completed) < EXPECTED and not done:
                time.sleep(1)
    games = [completed[i] for i in range(EXPECTED)]
    publish(games, a.dataset, a.manifest, a.nodes, sf_sha)

if __name__ == '__main__':
    main()
