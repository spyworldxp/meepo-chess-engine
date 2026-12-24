"""Offline audit of v12 encoded records, game splits, benchmark exclusions and sidecars.
Does not fit a model, load a network, or evaluate strength.
"""
import argparse
import collections
import json
from pathlib import Path
import chess
import numpy as np
from .common import SPLITS, digest, write_json_atomic
from .stream import Data

def check(ok, why):
    if not ok:
        raise ValueError(why)

def pos_key(board):
    return ' '.join(board.fen().split()[:4])

def audit(root, books):
    ds=Data(root)
    blocked=set()
    check([digest(p) for p in books] == ds.manifest['settings']['books_sha256'], 'wrong benchmark books')
    for book in books:
        for moves in Path(book).read_text().splitlines():
            if not moves.strip() or moves.startswith('#'): continue
            b=chess.Board()
            for move in moves.split(): b.push_uci(move)
            blocked.add(pos_key(b))
    games={}; positions={}; dedup=set(); stats={}; cohorts=collections.Counter()
    def observe(board, split):
        k=pos_key(board)
        check(k not in blocked,'benchmark overlap')
        check(positions.setdefault(k,split)==split,'exact cross-split position')
    for split in SPLITS:
        counts=collections.Counter()
        for entry in ds.shards(split):
            d=ds.load(entry);ro=d['record_offsets'];nr=0
            with (Path(root)/entry['records_file']).open(encoding='utf-8') as f:
                for nr,line in enumerate(f,1):
                    r=json.loads(line);i=nr-1;g=r['game']
                    check(split==r['split'] and games.setdefault(g,split)==split,'whole game collision')
                    cohorts[(r['source'],split,r['kind'])]+=1
                    rank=r['kind']=='ranking';b=chess.Board(r['root'] if rank else r['fen'])
                    check(b.is_valid(),'invalid board')
                    observe(b,split)
                    rk=(r['kind'],pos_key(b));check(rk not in dedup,'duplicate by kind/root');dedup.add(rk)
                    start,end=map(int,ro[i:i+2]); check(int(d['kind'][i])==int(rank),'sidecar kind')
                    rows=r['candidates'] if rank else [r]
                    check(end-start==len(rows),'sidecar group size')
                    for j,row in enumerate(rows,start):
                        check(d['cp'][j]==row['teacher_cp' if rank else 'cp'],'packed CP')
                        check(d['sign'][j]==(row['sign'] if rank else 1),'packed sign')
                        w=row.get('teacher_wdl' if rank else 'wdl')
                        if w is None:
                            check(np.all(d['wdl'][j]==-1),'fabricated WDL')
                        else:
                            check(np.allclose(d['wdl'][j], np.asarray(w)/sum(w), atol=1e-6,rtol=0),'WDL mismatch')
                            counts['actual_wdl_positions']+=1
                        outcome=row.get('outcome') if not rank else None
                        check(np.isnan(d['outcome'][j]) if outcome is None else d['outcome'][j]==outcome,'game outcome mismatch')
                        if outcome is not None:counts['known_outcome_positions']+=1
                        if not rank:
                            if 'white_cp' in r:
                                check(r['cp']==r['white_cp']*(1 if b.turn else -1),'legacy score POV')
                            continue
                        leaf=b.copy(stack=False);leaf.push_uci(row['move'])
                        for move in row['pv']:leaf.push_uci(move)
                        check(leaf.fen(en_passant='fen')==row['fen'] and row['sign']==(1 if b.turn==leaf.turn else -1),'PV replay/sign')
                        observe(leaf,split);counts['candidate_leaves']+=1
                    counts[r['kind']]+=1;counts['encoded_positions']+=len(rows)
            check(nr==entry['records'],'sidecar row count')
        stats[split]=dict(counts)
        check(counts['encoded_positions']==ds.manifest['splits'][split]['positions'],'manifest position count')
        check(counts['ranking']+counts['static']==ds.manifest['splits'][split]['records'],'manifest row count')
    batch=next(ds.batches('train',817291,0,2048))
    return dict(dataset_sha256=ds.sha256,unique_games=dict(collections.Counter(games.values())),
                unique_canonical_fens=dict(collections.Counter(positions.values())),blocked_benchmark_roots=len(blocked),
                whole_game_overlap=0,cross_split_exact_fen_overlap=0,benchmark_exact_fen_overlap=0,
                training_loader_first_batch_positions=len(batch['cp']),stats=stats,
                cohort_counts={':'.join(k):v for k,v in sorted(cohorts.items())},model_or_optimizer_loaded=False)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path);p.add_argument('report',type=Path);p.add_argument('--books',nargs='+',required=True)
    a=p.parse_args();res=audit(a.dataset,a.books);write_json_atomic(a.report,res);print(json.dumps(res))
if __name__=='__main__':main()
