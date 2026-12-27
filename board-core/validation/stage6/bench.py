"""Cold, color-neutral performance probe: isolated position/TT, interleaved trials.
Usage: nice -n 5 taskset -c 16-19 python bench.py MEEPO_STAGE6 /tmp/new-results
Requires python-chess; never counts startup/configuration as measured search time.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
from statistics import median
import time
import chess
import chess.engine

POSITIONS = [("start", chess.STARTING_FEN),
             ("castling", "r3k2r/p4ppp/8/3p4/3P4/8/P4PPP/R3K2R w KQkq - 0 16"),
             ("rook_endgame", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1")]
TRIALS = 6
MOVETIME_MS = 250
DEPTH = 6


def single(exe, threads, name, fen, mode):
    board = chess.Board(fen)
    engine = chess.engine.SimpleEngine.popen_uci(str(exe), timeout=45)
    try:
        assert engine.options['UseNNUE'].default is False and engine.options['Threads'].default == 1
        engine.configure({'Threads':threads,'Hash':16,'UseNNUE':False})
        # Clear/out-of-band configuration before reporting search/IPC wall time.
        engine.ping()
        game = object()
        # Flush python-chess's initial ucinewgame/ready handshake and any lazy
        # worker setup outside the measurement. A terminal root cannot seed the TT.
        terminal = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        warm = engine.play(terminal, chess.engine.Limit(depth=1), game=game,
                           info=chess.engine.INFO_ALL)
        assert warm.info['nodes'] == 0 and warm.info['depth'] == 0
        limit = (chess.engine.Limit(depth=DEPTH) if mode=='depth' else
                 chess.engine.Limit(time=MOVETIME_MS / 1000))
        before=time.perf_counter_ns()
        result=engine.play(board, limit, game=game, info=chess.engine.INFO_ALL)
        elapsed=(time.perf_counter_ns() - before) / 1e6
        i=result.info; assert result.move in board.legal_moves and i['nodes'] > 0
        assert i['depth'] == DEPTH if mode == 'depth' else i['depth'] >= 1
        return dict(threads=threads, mode=mode, pos=name, depth=i['depth'], nodes=i['nodes'],
                    engine_ms=round(i['time']*1000), reported_nps=i['nps'],
                    wall_ms=round(elapsed, 3), best=result.move.uci())
    finally:
        engine.quit()


def run(exe, out):
    exe=exe.resolve(strict=True)
    out.mkdir(exist_ok=False)
    rows=[]
    orders=list(itertools.permutations([1,2,4]))
    for trial in range(-1, TRIALS):
        for mode in (['clock','depth'] if trial % 2 else ['depth','clock']):
            for name, fen in POSITIONS:
                for threads in orders[trial % len(orders)]:
                    rows.append(dict(trial=trial,
                                     **single(exe, threads, name, fen, mode)))
    with (out/'raw.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n"); writer.writeheader()
        writer.writerows(rows)
    medians=[]
    for mode in ['depth','clock']:
        for threads in [1,2,4]:
            trials=[]
            for trial in range(TRIALS):
                group=[r for r in rows if r['trial']==trial and r['mode']==mode and r['threads']==threads]
                assert len(group)==len(POSITIONS)
                nodes=sum(r['nodes'] for r in group); wall=sum(r['wall_ms'] for r in group)
                trials.append(dict(nodes=nodes, wall_ms=wall,
                                   nps=1000*nodes/wall, mean_position_depth=sum(r['depth'] for r in group)/len(group)))
            medians.append(dict(mode=mode,threads=threads,**{
                k:round(median(r[k] for r in trials),3) for k in trials[0]}))
    data=dict(positions=POSITIONS,hash_mib_per_engine=16,depth=DEPTH,clock_ms=MOVETIME_MS,
              trials=TRIALS,warmups_excluded=1,affinity=sorted(os.sched_getaffinity(0)),
              sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),medians=medians)
    (out/'summary.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(medians,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable',type=Path); parser.add_argument('new_output',type=Path)
    args=parser.parse_args(); run(args.executable,args.new_output)
