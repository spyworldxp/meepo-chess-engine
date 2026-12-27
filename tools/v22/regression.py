"""Cold known-failure replay. No black-box engine score counts as proof of mate.
This position starts with a zero halfmove clock and no previous game moves; a
five-ply horizon cannot admit a draw claim by repetition or the fifty-move rule.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import chess
import chess.engine as E

FEN = "r4rk1/4b1p1/bq2p3/1pppR1PQ/p7/2PP2P1/PP3PB1/R5K1 b - - 0 22"


def probe(binary, limit):
    with E.SimpleEngine.popen_uci(binary) as e:
        opts = {"Threads": 1, "Hash": 16, "Move Overhead": 0, "Skill Level": 20,
                "UCI_LimitStrength": False, "SyzygyPath":"<empty>"}
        e.configure({k:v for k,v in opts.items() if k in e.options})
        b=chess.Board(FEN)
        with e.analysis(b,limit,game=object()) as analysis:
            lines=list(analysis); best=analysis.wait().move
        assert best in b.legal_moves
        full=[i for i in lines if i.get("pv") and i.get("depth") is not None]
        last=full[-1]
        for line in full:
            rr=b.copy()
            for m in line["pv"]:assert m in rr.legal_moves;rr.push(m)
        return dict(engine=e.id["name"],move=best.uci(),san=b.san(best),last_info_pv=[m.uci() for m in last["pv"]],
                    reported_depth=last["depth"],reported_nodes=last.get("nodes"),reported_time=last.get("time"),
                    reported_score_white=str(last["score"].white()),info_count=len(full))


def certificate(b, side, n, count):
    count[0]+=1
    if b.is_checkmate():return {} if b.turn!=side else None
    if n==0 or b.is_insufficient_material() or b.is_stalemate():return None
    moves=sorted(b.legal_moves,key=lambda m:(not b.gives_check(m),m.uci()))
    result={}
    if b.turn==side:
        for m in moves:
            b.push(m);t=certificate(b,side,n-1,count);b.pop()
            if t is not None:return {m.uci():t}
        return None
    for m in moves:
        b.push(m);t=certificate(b,side,n-1,count);b.pop()
        if t is None:return None
        result[m.uci()]=t
    return result


def audit(b,side,n,cert):
    legal={m.uci() for m in b.legal_moves}
    if not cert:
        assert b.is_checkmate() and b.turn!=side
        return 1
    assert n>0 and not b.is_game_over(claim_draw=True)
    assert (set(cert)<=legal and len(cert)==1) if b.turn==side else set(cert)==legal
    total=0
    for u,t in cert.items():
        b.push_uci(u);total+=audit(b,side,n-1,t);b.pop()
    return total


def main(a):
    b=chess.Board(FEN)
    output=dict(fen=FEN,scope="known V21 development regression, not held out",variants={},selected_move_proofs={})
    for label,binary in (("stable",a.stable),("v22",a.v22),("sf19",a.sf)):
        rows={}
        for name,limit in [("16k",E.Limit(nodes=16000)),("64k",E.Limit(nodes=64000)),("50ms",E.Limit(time=.05))]:
            rows[name]=probe(binary,limit)
        output["variants"][label]=dict(sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest(),probes=rows)
    # Complete search from each actually chosen 16k root, even if the move is different from Ra7.
    for u in sorted({"a8a7"}|{v["probes"]["16k"]["move"] for v in output["variants"].values()}):
        b.push_uci(u);count=[0];cert=certificate(b,b.turn,5,count)
        leaves=audit(b,b.turn,5,cert) if cert is not None else 0
        output["selected_move_proofs"][u]=dict(white_forces_mate_within_three=cert is not None,
                                              proof_leaves=leaves,visited=count[0],certificate=cert)
        b.pop()
    assert output["selected_move_proofs"]["a8a7"]["white_forces_mate_within_three"]
    choice=output["variants"]["v22"]["probes"]["16k"]["move"]
    output["passes_16k_known_regression"]=not output["selected_move_proofs"][choice]["white_forces_mate_within_three"]
    Path(a.out).write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
    print("16k choices",{k:v["probes"]["16k"]["san"] for k,v in output["variants"].items()},
          "avoids short mate",output["passes_16k_known_regression"])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stable","v22","sf","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
