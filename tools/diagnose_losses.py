#!/usr/bin/env python3
"""Post-match analysis only: find the first large evaluation drop in each loss."""
import argparse, json
from pathlib import Path
import chess
import chess.engine

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine");p.add_argument("report");p.add_argument("output");p.add_argument("--nodes",type=int,default=20000)
    p.add_argument("--cp",type=int,default=160);p.add_argument("--max-moves",type=int,default=45)
    a=p.parse_args(); report=json.loads(Path(a.report).read_text()); out=[]
    with chess.engine.SimpleEngine.popen_uci(a.engine) as e:
        e.configure({"Threads":1,"Hash":16,"Skill Level":20,"UCI_LimitStrength":False})
        def score(b): return e.analyse(b,chess.engine.Limit(nodes=a.nodes))["score"].pov(side).score(mate_score=10000)
        for g in report["games"]:
            if g["candidate_score"]!=0: continue
            b=chess.Board(); side=g["candidate_color"]=="white"
            for m in g["opening"].split(): b.push_uci(m)
            if "Clear Hash" in e.options:e.configure({"Clear Hash":None})
            found=None; j=0
            for mv in g["moves"]:
                if b.turn!=side: b.push_uci(mv);continue
                j+=1
                if j>a.max_moves:break
                fen=b.fen();num=b.fullmove_number;before=score(b);san=b.san(chess.Move.from_uci(mv));b.push_uci(mv)
                after=score(b)
                if before>=-180 and before-after>=a.cp:
                    found=dict(fullmove=num,fen=fen,uci=mv,san=san,before_cp=before,after_cp=after)
                    break
            out.append(dict(opening=g["opening"],candidate_color=g["candidate_color"],first_large_drop=found))
    with open(a.output,"x") as f: json.dump(dict(nodes=a.nodes,cp_cutoff=a.cp,max_candidate_moves=a.max_moves,events=out),f,indent=2)
    print(f'First large drops in {sum(x["first_large_drop"] is not None for x in out)}/{len(out)} losses')
if __name__=="__main__":main()
