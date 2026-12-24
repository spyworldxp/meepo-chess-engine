#!/usr/bin/env python3
"""Independently replay a verify_reference/benchmark_pairs JSON and write PGN."""
import argparse,json
from collections import Counter
from pathlib import Path
import chess, chess.pgn

def export(report,output,me,them,date=None):
    r=json.loads(Path(report).read_text()); outcomes=Counter()
    with open(output,"x",encoding="utf-8") as f:
        for i,g in enumerate(r["games"]):
            white=g["candidate_color"]=="white"
            game=chess.pgn.Game()
            game.headers.update(Event=f"Meepo controlled match: {r['opening_file']}",Site="Cloud test host",Date=date or r.get("run_date","????.??.??"),
                Round=str(i+1),White=me if white else them,Black=them if white else me,Result=g["result"],
                TimeControl="?", MoveTimeMs=str(r["ms_per_move"]), CandidateSHA256=r["candidate_sha256"], ReferenceSHA256=r["reference_sha256"])
            node=game;b=chess.Board()
            for s in g["opening"].split():
                m=b.parse_uci(s);b.push(m);node=node.add_variation(m)
            node.comment="End of predetermined opening; colors reversed for the paired game."
            for s in g["moves"]:
                m=b.parse_uci(s);b.push(m);node=node.add_variation(m)
            end=b.outcome(claim_draw=True)
            assert b.result(claim_draw=True)==g["result"] and b.ply()==g["plies"]
            k='unfinished' if end is None else ('draws' if end.winner is None else ('wins' if end.winner==white else 'losses'))
            outcomes[k]+=1
            game.headers["Termination"]=end.termination.name.lower().replace("_"," ") if end else "unfinished: ply cap"
            print(game,file=f,end="\n" if i+1==len(r["games"]) else "\n\n")
    assert all(outcomes[k]==r[k] for k in ("wins","draws","losses","unfinished")),outcomes
    print(dict(outcomes))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report");p.add_argument("pgn");p.add_argument("candidate_name");p.add_argument("reference_name")
    a=p.parse_args();export(a.report,a.pgn,a.candidate_name,a.reference_name)
