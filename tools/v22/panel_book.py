#!/usr/bin/env python3
"""Freeze a new 25-position book (original randomized play, SF selects acceptable lines).
Use --prior-text for UCI-line historical books; --prior-v20 for the V20 result directory.
No Meepo engine or outcomes are consulted.
"""
import argparse, gzip, hashlib, json, random
from pathlib import Path
import chess, chess.engine as E, chess.pgn
SEED=2026122722
BASES=['e4 e5 Nf3 Nc6','e4 c5 Nf3 d6','e4 c5 Nf3 Nc6','e4 e6 d4 d5','e4 c6 d4 d5','e4 d6 d4 Nf6','d4 d5 c4 e6','d4 d5 Nf3 Nf6','d4 Nf6 c4 g6','d4 Nf6 c4 e6','c4 e5 Nc3 Nf6','Nf3 d5 g3 Nf6','e4 e5 Bc4 Nf6','d4 d5 c4 c6','c4 c5 Nf3 Nc6','e4 c5 Nc3 Nc6']
BASES+=['d4 Nf6 c4 c5','e4 Nf6 e5 Nd5','e4 e5 Nf3 Nf6','d4 d5 c4 dxc4','e4 c5 Nf3 e6','c4 Nf6 Nc3 e5','Nf3 Nf6 c4 c5','d4 Nf6 Nf3 g6','e4 e5 Nc3 Nf6']
def key(b):
    return min(' '.join(v.fen().split()[:4]) for v in (b,b.mirror()))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prior(a):
    old=set(); files={}
    def record(p): files[str(Path(p).name)+':'+sha(p)[:12]]=sha(p)
    for p in a.prior_text:
        record(p)
        for line in Path(p).read_text().splitlines():
            line=line.partition('#')[0].strip()
            if not line:continue
            b=chess.Board()
            for u in line.split(): b.push_uci(u); old.add(key(b))
    d=Path(a.prior_v20);p=d/'openings.json';record(p)
    for row in json.loads(p.read_text()): old.add(key(chess.Board(row['fen'])))
    p=d/'labels.jsonl.gz'; record(p)
    for row in gzip.open(p,'rt'): old.add(key(chess.Board(json.loads(row)['fen'])))
    for p in (d/'train-pgn.gz',d/'stable-pgn.gz',d/'candidate-pgn.gz'):
        record(p)
        with gzip.open(p,'rt') as f:
            while (g:=chess.pgn.read_game(f)) is not None:
                b=g.board()
                for m in g.mainline_moves(): b.push(m); old.add(key(b))
    for p in sorted(Path(a.prior_v21).glob('*-pgn.gz'))+list(map(Path,a.extra_pgn)):
        record(p)
        with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
            while (g:=chess.pgn.read_game(f)) is not None:
                assert not g.errors
                b=g.board()
                for m in g.mainline_moves(): b.push(m); old.add(key(b))
    p=Path(a.prior_v21)/'openings.json';record(p)
    for row in json.loads(p.read_text())['roots']:old.add(key(chess.Board(row['fen'])))
    return old,files
def make(a):
    old,files=prior(a); accepted=set(); roots=[]
    with E.SimpleEngine.popen_uci(a.sf,timeout=60) as e:
        assert e.id['name']=='Stockfish 19'
        e.configure({'Threads':1,'Hash':16,'Skill Level':20,'UCI_LimitStrength':False})
        for i,base in enumerate(BASES):
            rng=random.Random(SEED+i)
            for attempt in range(100):
                b=chess.Board()
                for s in base.split():b.push_san(s)
                for _ in range(8):
                    rr=e.analyse(b,E.Limit(nodes=2200),multipv=5,game=object())
                    def score(r):return r['score'].pov(b.turn).score(mate_score=20000)
                    best=score(rr[0]);b.push(rng.choice([r['pv'][0] for r in rr if score(r)>=best-55]))
                cp=e.analyse(b,E.Limit(nodes=16000),game=object())['score'].white().score(mate_score=20000)
                if abs(cp)<=55 and key(b) not in accepted|old:break
            else:raise RuntimeError(('No eligible root',i))
            accepted.add(key(b));roots.append(dict(id=i,fen=b.fen(),moves=[m.uci() for m in b.move_stack],base=base,white_cp=cp,attempt=attempt))
    out=dict(seed=SEED,method='SF19 MultiPV5 2200 nodes per book step; independent 16k balance screen; no match data',balance_abs_cp=55,excluded_positions_including_reflections=len(old),excluded_files_sha256=files,overlap_with_prior=len(accepted&old),stockfish_sha256=sha(a.sf),roots=roots)
    Path(a.out).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sf',required=True);p.add_argument('--out',required=True);p.add_argument('--prior-text',nargs='*',default=[]);p.add_argument('--prior-v20',required=True);p.add_argument('--prior-v21',required=True);p.add_argument('--extra-pgn',nargs='*',default=[]);make(p.parse_args())
