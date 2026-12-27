#!/usr/bin/env python3
"""Check exact puzzle labels without using the motif generator or Stockfish."""
import argparse
import json
from pathlib import Path
import chess
import chess.syzygy
from diagnostics_score import DEV, prove_attack, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots",type=Path);p.add_argument("tb",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    data=json.loads(a.roots.read_text())
    assert data["kpk_sha256"]==sha(a.tb/"KPvK.rtbw")
    audit={"roots_sha256":sha(a.roots),"counts":{},"minimax_nodes":0,"legal_actions_checked":0}
    with chess.syzygy.open_tablebase(str(a.tb)) as t:
        for r in data["roots"]:
            b=chess.Board(r["fen"]); g=r["group"];gold=set()
            assert b.is_valid() and not b.is_game_over(claim_draw=True) and b.fen()!=DEV
            assert len(list(b.legal_moves))==r["legal"]
            wdl={}
            for move in list(b.legal_moves):
                mover=b.turn; b.push(move)
                if g in ("quiet_attack","checking_tactic"):
                    won,visits=prove_attack(b,mover,2)
                    assert not b.is_checkmate() # exactly rather than <= two
                    if won:
                        gold.add(move.uci())
                    audit["minimax_nodes"]+=visits
                elif g=="quiet_defense":
                    won,visits=prove_attack(b,b.turn,3)
                    if not won:
                        gold.add(move.uci())
                    audit["minimax_nodes"]+=visits
                elif g=="kpk":
                    wdl[move.uci()]=0 if b.is_insufficient_material() else -t.probe_wdl(b)
                else:
                    assert move.uci() in r["child_cp"]
                audit["legal_actions_checked"]+=1
                b.pop()
            if g=="kpk":
                assert wdl==r["wdl_by_move"]
                gold={k for k,v in wdl.items() if v==max(wdl.values())}
            if "child_cp" in r:
                assert set(r["child_cp"])=={m.uci() for m in b.legal_moves}
                gold={k for k,v in r["child_cp"].items() if v>=max(r["child_cp"].values())-25}
            assert gold==set(r["answers"]),r["id"]
            if g in ("quiet_attack","quiet_defense","quiet_middlegame"):
                assert all(not (b.gives_check(m) or b.is_capture(m) or m.promotion) for m in map(chess.Move.from_uci,gold))
            if g=="checking_tactic":
                assert all(b.gives_check(m) for m in map(chess.Move.from_uci,gold))
            if g=="capture_middlegame":
                assert all(b.is_capture(m) for m in map(chess.Move.from_uci,gold))
            audit["counts"][g]=audit["counts"].get(g,0)+1
    audit.update(status="PASS",scope="Legal action coverage on 40 roots; independent exhaustive minimax gold on 20, exact tablebase on eight; 12 reference-engine labels checked for completeness and scoring consistency, not proof.")
    a.out.write_text(json.dumps(audit,sort_keys=True,indent=2)+"\n")
    print(audit)

if __name__=="__main__":
    main()
