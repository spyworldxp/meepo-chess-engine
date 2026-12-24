#!/usr/bin/env python3
"""Independent tactical/zugzwang checks and diagnostic fixed-node ablation."""
import argparse,json
from pathlib import Path
import chess,chess.engine
from verify_tactics import cases

def mode(e,name):
    e.configure({"Search Refinement":name,"Root Policy":"classic","Hash":16,"Search Stats":True})
def clear(e):e.configure({"Clear Hash":None})
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine");p.add_argument("output");p.add_argument("--teacher")
    p.add_argument("--losses",default="docs/matches-v5/loss-review.json")
    a=p.parse_args()
    losses=[r["first_large_drop"] for r in json.loads(Path(a.losses).read_text())["events"] if r["first_large_drop"]]
    matecases=list(cases(6,93727));output=[]
    with chess.engine.SimpleEngine.popen_uci(a.engine,timeout=60) as e:
        for name in ("classic","singular","adaptive","correction"):
            mode(e,name);diagnoses=[];passed=0;edge=[]
            for position,expected in matecases:
                clear(e);x=e.play(position,chess.engine.Limit(nodes=12000),game=object(),info=chess.engine.INFO_ALL)
                passed+=int(x.move in expected)
            for row in losses:
                board=chess.Board(row["fen"])
                for n in (20000,100000,500000) if row["fullmove"]==32 else (20000,100000):
                    clear(e)
                    v=e.analyse(board,chess.engine.Limit(nodes=n),game=object(),info=chess.engine.INFO_ALL)
                    mv=v["pv"][0]
                    trace=v.get("string","")
                    result=dict(move_number=row["fullmove"],fen=row["fen"],nodes_limit=n,best=mv.uci(),depth=v["depth"],score=str(v["score"].pov(board.turn)),reported_nodes=v["nodes"],stats=trace)
                    assert mv in board.legal_moves and v["nodes"]<=n,result
                    diagnoses.append(result)
            # Actual terminal positions, 50-move draw, constrained pawn ending;
            # no late selective null or singular extension in sparse pawn play.
            for fen in ("7k/6Q1/6K1/8/8/8/8/8 b - - 100 51","7k/5Q2/6K1/8/8/8/8/8 b - - 0 1","8/8/8/4k3/8/4K3/4P3/8 w - - 0 1"):
                board=chess.Board(fen);assert board.is_valid();clear(e);v=e.play(board,chess.engine.Limit(nodes=4000),game=object(),info=chess.engine.INFO_ALL)
                assert ((v.move is None or v.move==chess.Move.null()) if not any(board.legal_moves) else v.move in board.legal_moves)
                data=dict(fen=fen,move=v.move.uci() if v.move else None,stats=v.info.get("string",""))
                edge.append(data)
            output.append(dict(mode=name,mates=passed,mate_cases=len(matecases),diagnostics=diagnoses,edges=edge))
            print(name,"mates",passed,"/",len(matecases),"Italian",[(r["nodes_limit"],r["best"],r["depth"]) for r in diagnoses if r["move_number"]==32],flush=True)
    if a.teacher:
        # Evaluate chosen moves with the SAME full-strength teacher at the
        # SAME forced-root budget. This is a selected diagnostic, not Elo.
        label={}
        with chess.engine.SimpleEngine.popen_uci(a.teacher,timeout=60) as teacher:
            teacher.configure({k:v for k,v in {"Hash":16,"Threads":1,"Skill Level":20,"UCI_LimitStrength":False}.items() if k in teacher.options})
            for run in output:
                for row in run["diagnostics"]:
                    if row["nodes_limit"]!=100000:continue
                    board=chess.Board(row["fen"]);m=chess.Move.from_uci(row["best"])
                    k=(row["fen"],row["best"])
                    if k not in label:
                        clear(teacher)
                        full=teacher.analyse(board,chess.engine.Limit(nodes=100000),game=object(),info=chess.engine.INFO_ALL)
                        first=full["pv"][0]
                        forced={}
                        for candidate in dict.fromkeys([first,m]):
                            clear(teacher)
                            v=teacher.analyse(board,chess.engine.Limit(nodes=100000),game=object(),root_moves=[candidate],info=chess.engine.INFO_ALL)
                            forced[candidate.uci()]=v["score"].pov(board.turn).score(mate_score=10000)
                        label[k]=dict(teacher_best=first.uci(),teacher_best_forced_cp=forced[first.uci()],teacher_selected_forced_cp=forced[m.uci()],teacher_regret_cp=max(0,forced[first.uci()]-forced[m.uci()]))
                    row.update(label[k])
    with open(a.output,"x") as f:json.dump(output,f,indent=2)
if __name__=="__main__":main()
