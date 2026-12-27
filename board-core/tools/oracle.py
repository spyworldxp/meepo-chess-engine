#!/usr/bin/env python3
"""Dev-only orthodox legal-move/perft(2) differential, independent of Meepo.

From board-core run: cargo build --release && python tools/oracle.py
Requires the Python `chess==1.11.2` package (python-chess 1.999); it is not
linked into the board library or its CLI. Use --reference-only to fingerprint
just the expected corpus, or --binary to point to another meepo-perft build.
"""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

import chess

# Fixtures cover rules that unbiased opening playouts rarely sample. Each is
# also tested with colours swapped and ranks reflected by the independent lib.
CASES = {
    'start': chess.STARTING_FEN,
    'kiwipete': 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
    'rooks-and-castling-rights': 'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
    'castle-through-attacked-f1': '4k3/8/8/1b6/8/8/8/R3K2R w KQ - 0 1',
    'castle-while-in-check': '1k2r3/8/8/8/8/8/8/R3K2R w KQ - 0 1',
    'queenside-castle-attacked-b1': '1r2k3/8/8/8/8/8/8/R3K3 w Q - 0 1',
    'rook-attacked-may-castle': '4k2r/8/8/8/8/8/8/4K2R w K - 0 1',
    'castle-lost-rights': 'r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1',
    'ep-two-capturers': '4k3/8/8/2PpP3/8/8/8/4K3 w - d6 0 2',
    'ep-horizontal-discovery': '4k3/8/8/r4pPK/8/8/8/8 w - f6 0 2',
    'ep-file-pin': 'k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 2',
    'ep-removes-checker': 'k7/8/8/3pP3/4K3/8/8/8 w - d6 0 2',
    'ep-absent-capturer': '4k3/8/8/3p4/8/8/8/4K3 w - d6 0 2',
    'promotion-quiet-and-capture': '1r5k/P7/8/8/8/8/7p/4K3 w - - 0 1',
    'double-check': '4r2k/8/8/8/1b6/8/8/4K3 w - - 0 1',
    'king-capture-unmasks-slider': '7k/8/8/8/8/8/3r3r/3K4 w - - 0 1',
    'pinned-knight': '4r2k/8/8/8/8/8/4N3/4K3 w - - 0 1',
    'endgame-ep-perft': '8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1',
    'stalemate': '7k/5Q2/6K1/8/8/8/8/8 b - - 0 1',
    'checkmate': '7k/6Q1/6K1/8/8/8/8/8 b - - 0 1',
}


def make_corpus(seed, games, plies):
    rng = random.Random(seed)
    corpus = {}
    origins = []

    def add(board, label):
        if not board.is_valid():
            raise ValueError(f'invalid reference position {label}: {board.fen()} ({board.status()})')
        # Keep uncapturable EP squares in FEN after any double push; ignore
        # clocks for de-duplication as they do not change legal move lists.
        fen = board.fen(en_passant='fen')
        key = ' '.join(fen.split()[:4])
        corpus.setdefault(key, (label, fen))

    for name, fen in CASES.items():
        board = chess.Board(fen)
        for label, b in ((name, board), (name + '-mirror', board.mirror())):
            add(b, label)
            if not b.is_game_over():
                origins.append(b)
    fixed = len(corpus)
    for game in range(games):
        b = chess.Board() if game % 2 == 0 else rng.choice(origins).copy(stack=False)
        for ply in range(1, plies + 1):
            moves = sorted(b.legal_moves, key=lambda m: m.uci())
            if not moves:
                break
            b.push(rng.choice(moves))
            if ply % 4 == 1 or b.is_check() or b.is_stalemate():
                add(b, f'game={game},ply={ply}')
    return list(corpus.values()), fixed


def reference(fen, stats):
    b = chess.Board(fen)
    moves = list(b.legal_moves)
    stats['check'] += b.is_check()
    stats['mate'] += b.is_checkmate()
    stats['stalemate'] += b.is_stalemate()
    stats['castling'] += any(b.is_castling(m) for m in moves)
    stats['promotion'] += any(m.promotion for m in moves)
    stats['legal_ep'] += b.has_legal_en_passant()
    stats['ep_target'] += b.ep_square is not None
    d2 = 0
    for m in moves:
        b.push(m)
        d2 += b.legal_moves.count()  # canonical perft does not stop at claimable draws
        b.pop()
    return d2, sorted(m.uci() for m in moves)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, default=os.environ.get('MEEPO_PERFT') or
                   Path(__file__).resolve().parents[1] / 'target/release/meepo-perft')
    p.add_argument('--reference-only', action='store_true')
    p.add_argument('--seed', type=lambda value: int(value, 0), default=0x4D4545504F3233)
    p.add_argument('--games', type=int, default=64)
    p.add_argument('--plies', type=int, default=112)
    a = p.parse_args()
    if a.games < 0 or a.plies < 1:
        p.error('expected games >= 0 and plies >= 1')
    corpus, fixed = make_corpus(a.seed, a.games, a.plies)
    stats = Counter()
    expected = [reference(fen, stats) for _, fen in corpus]
    fingerprint = hashlib.sha256()
    for (_, fen), (d2, moves) in zip(corpus, expected):
        fingerprint.update(f"{fen}\t{d2}\t{' '.join(moves)}\n".encode('ascii'))
    print(f'Python {platform.python_version()}, chess {chess.__version__}; seed={a.seed:#x}, '
          f'playouts={a.games}, max_plies={a.plies}; {len(corpus)} distinct FEN4s '
          f'({fixed} fixed + {len(corpus)-fixed} from playouts).', flush=True)
    print(f'Reference fingerprint: {fingerprint.hexdigest()}\n'
          f'Coverage (positions): {dict(sorted(stats.items()))}\n'
          f'Legal root moves: {sum(len(m) for _, m in expected)}; '
          f'depth-2 leaves: {sum(n for n, _ in expected)}.', flush=True)
    if a.reference_only:
        return
    proc = subprocess.run([str(a.binary.resolve()), 'oracle'], input=''.join(
        fen + '\n' for _, fen in corpus), capture_output=True, text=True, timeout=180)
    if proc.returncode:
        sys.exit(f'Candidate returned {proc.returncode}: {proc.stderr[-2000:]}')
    rows = proc.stdout.splitlines()
    if len(rows) != len(corpus):
        sys.exit(f'Candidate returned {len(rows)} lines, expected {len(corpus)}.')
    failures = 0
    for (label, fen), (nodes, moves), row in zip(corpus, expected, rows):
        count, sep, raw_moves = row.partition('\t')
        candidate = raw_moves.split()   # sort lists, not sets, so duplicates fail too
        if not (sep and count == str(nodes) and sorted(candidate) == moves):
            failures += 1
            if failures <= 8:
                print(f'MISMATCH {label}: {fen}\n  perft(2) expected {nodes}, got {count!r}; '
                      f'missing {sorted(set(moves)-set(candidate))}; '
                      f'extra {sorted(set(candidate)-set(moves))}; '
                      f'duplicates {sorted(k for k,v in Counter(candidate).items() if v>1)}', file=sys.stderr)
    if failures:
        sys.exit(f'FAIL: {failures}/{len(corpus)} positions differed.')
    print(f'PASS: all {len(corpus)} complete legal UCI move lists and perft(2) counts match.')


if __name__ == '__main__':
    main()
