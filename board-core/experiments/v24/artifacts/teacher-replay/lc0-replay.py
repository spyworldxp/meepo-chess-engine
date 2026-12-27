#!/usr/bin/env python3
"""Replay an LC0 v0.32.1 MCTS teacher for the Meepo V24 five-teacher pilot.

Requires python-chess 1.999 and a locally installed LC0 with ONNX-CUDA support.
Obtain the teacher's network independently; no teacher code/weights are embedded.
Set LD_LIBRARY_PATH for your ONNX/CUDA/cuDNN installation if needed.
"""
import argparse, hashlib, json, os
from pathlib import Path
import chess, chess.engine

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser()
    for arg in ('engine','network','positions','output'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--limit', type=int)
    a=p.parse_args()
    if digest(a.network)!='bc27a6cae8ad36f2b9a80a6ad9dabb0d6fda25b1e7f481a79bc359e14f563406':
        p.error('not the preregistered T1 256x10 network')
    if a.limit is not None and a.limit<1:
        p.error('--limit must be positive')
    rows=[json.loads(x) for x in a.positions.read_text().splitlines()]
    if len({r['id'] for r in rows})!=len(rows):
        p.error('duplicate position id')
    if a.output.exists():p.error('refusing to overwrite an existing result')
    flags=['--backend=onnx-cuda','--backend-opts=threads=1','--weights='+str(a.network.resolve()),'--threads=1','--minibatch-size=8','--max-prefetch=0','--smart-pruning-factor=0','--nncache=4096','--show-wdl','--score-type=WDL_mu']
    env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    partial=a.output.with_suffix(a.output.suffix+'.partial')
    with partial.open('x') as f, chess.engine.SimpleEngine.popen_uci([str(a.engine.resolve()),*flags], timeout=90,env=env) as engine:
        assert engine.id['name']=='Lc0 v0.32.1'
        for r in rows[:a.limit]:
            b=chess.Board(r['fen'])
            if not b.is_valid() or b.is_game_over():raise ValueError(r['id']+' illegal or terminal')
            with engine.analysis(b,chess.engine.Limit(nodes=128), game=object()) as job:
                result=job.wait(); info=job.info.copy()
            m=result.move; assert m in b.legal_moves and info['pv'][0]==m
            s=info['score'].pov(b.turn); cp,mate=s.score(),s.mate()
            assert (cp is None)!=(mate is None) and info['nodes']>0
            wdl=list(info['wdl'].pov(b.turn)); assert min(wdl)>=0 and sum(wdl)==1000
            print(json.dumps(dict(id=r['id'],fen=r['fen'],cp=cp,mate=mate,bestmove=m.uci(),depth=info['depth'],nodes=info['nodes'],wdl=wdl),separators=(',',':')),file=f)
        engine.quit()
    partial.rename(a.output)

if __name__=='__main__':main()
