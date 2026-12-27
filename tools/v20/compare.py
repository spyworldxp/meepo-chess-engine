#!/usr/bin/env python3
"""Matched same-opening, same-color SF19 controls; bootstrap whole openings, not independent games."""
from collections import Counter
import argparse, gzip, json, random, statistics
from pathlib import Path
import chess.pgn

def key(b):return min(' '.join(x.fen().split()[:4]) for x in (b,b.mirror()))
def load(path):
    results={}; post=set();roots=set()
    with gzip.open(path,'rt') as stream:
        while (g:=chess.pgn.read_game(stream)):
            b=g.board();skip=int(g.headers['BookPly'])
            for move in g.mainline_moves():
                b.push(move)
                if b.ply()==skip:roots.add(key(b))
                if b.ply()>=skip:post.add(key(b))
            outcome=b.outcome(claim_draw=True); assert outcome and outcome.result()==g.headers['Result']; color=g.headers['MeepoColor']=='white';k=(int(g.headers['OpeningID']),color);assert k not in results;results[k]=0.5 if outcome.winner is None else float(outcome.winner==color)
    return results,post,roots

def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('output',type=Path);a=p.parse_args();d=a.folder; C,cp,cr=load(d/'candidate-pgn.gz');S,sp,sr=load(d/'stable-pgn.gz');assert C.keys()==S.keys();assert cr==sr and len(cr)==16 and len(S)==32; origins=sorted({o for o,c in C}); deltas=[(C[i,True]+C[i,False]-S[i,True]-S[i,False])/2 for i in origins];r=random.Random(2026122720);boot=sorted(statistics.mean(r.choices(deltas,k=16)) for _ in range(10000)); cc=Counter('better' if x>0 else 'worse' if x<0 else 'same' for x in deltas);wins=Counter('better' if C[k]>S[k] else 'worse' if C[k]<S[k] else 'same' for k in C)
    with gzip.open(d/'labels.jsonl.gz','rt') as f:train={line['canonical_position'] for s in f if (line:=json.loads(s))['split']=='train'}
    diff=statistics.mean(deltas);out={'same_opening_color_games':len(C),'matched_openings':len(origins),'score_gain_percentage_points':100*diff,'per_opening_score_change':dict(zip(origins,deltas)),'better_equal_worse_opening_pairs':dict(cc),'better_equal_worse_matched_games':dict(wins),'paired_cluster_bootstrap_score_gain_percentage_points_2p5_97p5':[100*boot[249],100*boot[9749]],'bootstrap':'illustrative interval only; 10,000 resamples of 16 two-game opening clusters, seed 2026122720','external_opening_roots_in_train_labels':len(cr&train),'candidate_postbook_boards_in_train_labels':len(cp&train),'stable_postbook_boards_in_train_labels':len(sp&train),'note':'Openings are frozen. A later in-game transposition or common endgame may occur; shared post-book positions are counted, not silently removed.'};a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
