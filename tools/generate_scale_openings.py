#!/usr/bin/env python3
"""Freeze two novel balanced, paired-match opening sets before fit/results."""
import argparse,random
from pathlib import Path
import chess,chess.engine
from generate_ranking import cfg
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sf');p.add_argument('base_book');p.add_argument('screen');p.add_argument('confirmation');p.add_argument('--pairs',type=int,default=12);a=p.parse_args()
    starts=[l for l in Path(a.base_book).read_text().splitlines()if l and not l.startswith('#')];keys=set()
    with chess.engine.SimpleEngine.popen_uci(a.sf,timeout=120)as e:
        cfg(e)
        for path,seed in [(a.screen,76091),(a.confirmation,76092)]:
            rng=random.Random(seed);rows=[];i=0
            while len(rows)<a.pairs and i<250:
                b=chess.Board();game=object()
                for mv in starts[i%len(starts)].split():b.push_uci(mv)
                i+=1
                for _ in range(rng.randrange(5,10)):
                    top=e.analyse(b,chess.engine.Limit(nodes=4000),multipv=4,game=game)
                    best=top[0]['score'].pov(b.turn).score()
                    if best is None:break
                    plausible=[r['pv'][0]for r in top if r.get('pv')and r['score'].pov(b.turn).score() is not None and best-r['score'].pov(b.turn).score()<=55]
                    if not plausible:break
                    b.push(rng.choice(plausible))
                    if b.is_game_over(claim_draw=True):break
                if b.is_game_over(claim_draw=True):continue
                score=e.analyse(b,chess.engine.Limit(nodes=20000),game=object())['score'].pov(b.turn).score()
                key=' '.join(b.fen().split()[:4])
                if len(b.move_stack)<10 or score is None or abs(score)>100 or key in keys:continue
                keys.add(key);rows.append(' '.join(m.uci()for m in b.move_stack))
            assert len(rows)==a.pairs
            Path(path).write_text('# Original balanced openings generated with frozen SF19 via 4000-node MultiPV; seed '+str(seed)+'\n'+'\n'.join(rows)+'\n')
if __name__=='__main__':main()
