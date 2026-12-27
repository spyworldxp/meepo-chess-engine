#!/usr/bin/env python3
"""V22 independent diagnostics. No Meepo output or historical match inputs used."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import random

import chess
import chess.engine
import chess.syzygy

SEED = 0x22D3F335
FILES = chess.FILE_NAMES
GROUPS = ("quiet_attack", "quiet_defense", "checking_tactic", "kpk", "quiet_middlegame", "capture_middlegame")
COUNTS = (6, 8, 6, 8, 6, 6)


def moves(b):
    return sorted(b.legal_moves, key=lambda m: m.uci())


def mirror(b, flag):
    return b.mirror() if flag else b


def quiet(b, m):
    return not (b.is_capture(m) or m.promotion or b.gives_check(m))


@functools.lru_cache(32768)
def mates_one(fen):
    b = chess.Board(fen)
    out = []
    # Final mating moves must give check. No restriction on earlier moves.
    for m in b.legal_moves:
        if b.gives_check(m):
            b.push(m)
            if b.is_checkmate():
                out.append(m.uci())
            b.pop()
    return tuple(sorted(out))


@functools.lru_cache(32768)
def wins_two(fen, first_only=False):
    b = chess.Board(fen)
    if b.outcome(claim_draw=True):
        return ()
    easy = mates_one(fen)
    if easy and first_only:
        return easy[:1]
    out = list(easy)
    for m in sorted(b.legal_moves, key=lambda m: (not b.gives_check(m), not b.is_capture(m), m.uci())):
        if m.uci() in easy:
            continue
        b.push(m)
        replies = list(b.legal_moves)
        good = bool(replies) and not b.is_insufficient_material()
        # Every legal defense has to admit a mate in one to prove a win.
        for reply in replies:
            b.push(reply)
            if not mates_one(b.fen()):
                good = False
            b.pop()
            if not good:
                break
        b.pop()
        if good:
            out.append(m.uci())
            if first_only:
                break
    return tuple(sorted(out))


def motif(r):
    b = chess.Board(None)
    # Sparse synthetic legal positions. Vary both corner and attack side;
    # no V21 board, game, learned model, or Meepo result as a seed.
    dk = r.choice(["a8", "b8", "h8", "g8", "a7", "h7", "b7", "g7"])
    dk = chess.parse_square(dk)
    ak = r.choice([sq for sq in chess.SQUARES if 2 <= chess.square_distance(sq, dk) <= 6])
    b.set_piece_at(dk, chess.Piece(chess.KING, chess.BLACK))
    b.set_piece_at(ak, chess.Piece(chess.KING, chess.WHITE))
    for color, pts, upper in [
            (chess.WHITE, r.choice(([5,2], [5,3], [5,1,1], [4,4], [5,4], [5,2,1], [4,2,1])), 5),
            (chess.BLACK, r.choice(([4], [3,1], [2], [1,1], [4,1], [5,1], [2,1,1])), 4)]:
        for pt in pts:
            squares = [sq for sq in chess.SQUARES if b.piece_at(sq) is None and
                       chess.square_distance(sq, dk) <= upper and
                       (pt != chess.PAWN or 0 < chess.square_rank(sq) < 7)]
            sq = r.choice(squares)
            b.set_piece_at(sq, chess.Piece(pt, color))
    return b


def exact_entry(b, good, evidence):
    return {"fen": b.fen(), "answers": sorted(good), "legal": len(list(b.legal_moves)), "evidence": evidence}


def motifs(r):
    out = {x: [] for x in GROUPS[:3]}
    seen = set()
    for n in range(1, 30000):
        if all(len(out[k]) >= COUNTS[i] for i,k in enumerate(GROUPS[:3])):
            print("motif attempts", n-1, flush=True)
            return out
        z = motif(r)
        # Cycling attacker/defender avoids result-dependent branching of RNG.
        z.turn = n % 3 == 0
        b = mirror(z, bool(n%2))
        if not b.is_valid() or b.is_check() or b.outcome(claim_draw=True):
            continue
        f = b.fen()
        if f in seen:
            continue
        seen.add(f)
        if z.turn == chess.WHITE:
            if mates_one(f) or (len(out["quiet_attack"])>=6 and len(out["checking_tactic"])>=6):
                continue
            a = wins_two(f)
            if not a:
                continue
            ms = [chess.Move.from_uci(x) for x in a]
            k = ("quiet_attack" if all(quiet(b,m) for m in ms) else
                 "checking_tactic" if all(b.gives_check(m) for m in ms) else None)
            if k and len(out[k]) < 6:
                out[k].append(exact_entry(b, a, "All legal moves forcing mate in two; no mate in one."))
                print(k, len(out[k]), "attempt", n, flush=True)
        elif len(out["quiet_defense"])<8:
            # Require a literal threat on retaining position; hypothetical pass
            # is only the inclusion screen. Gold labels come from all legal moves.
            p = b.copy(stack=False)
            p.push(chess.Move.null())
            if not wins_two(p.fen(), True):
                continue
            if len(list(b.legal_moves)) < 6:
                continue
            good = []
            for m in moves(b):
                b.push(m)
                # Immediate defensive checkmate is also an escape; never
                # count stalemate as an attacker's win.
                escape = not bool(wins_two(b.fen(), True))
                b.pop()
                if escape:
                    good.append(m)
                    if len(good)>3 or not quiet(b,m):
                        break
            if 1<=len(good)<=3 and all(quiet(b,m) for m in good):
                out["quiet_defense"].append(exact_entry(b, [m.uci() for m in good],
                    "Only moves not conceding forced mate in <=2 opponent moves; all are noncapture, noncheck. Not proof they draw or win."))
                print("quiet_defense", len(out["quiet_defense"]), "attempt", n, flush=True)
    raise RuntimeError("insufficient motifs")


def kpk_roots(r, tbdir):
    out = []
    with chess.syzygy.open_tablebase(tbdir) as tb:
        while len(out)<8:
            b=chess.Board(None)
            a,c,p=r.sample(list(chess.SQUARES),3)
            if chess.square_rank(p) not in (1,2,3,4,5):
                continue
            b.set_piece_at(a,chess.Piece(6,True))
            b.set_piece_at(c,chess.Piece(6,False))
            b.set_piece_at(p,chess.Piece(1,True))
            b.turn=r.randrange(2)==1
            b=mirror(b,bool(len(out)%2))
            if not b.is_valid() or b.is_check() or b.outcome(claim_draw=True):
                continue
            scores = {}
            for m in moves(b):
                b.push(m)
                if len(b.piece_map())==2:
                    sc=0
                else:
                    sc=-tb.probe_wdl(b)
                b.pop()
                scores[m.uci()]=sc
            best = max(scores.values())
            # Four pawn-side wins, four drawn holds; avoid all-equivalent roots.
            if best!=(2 if len(out)%2==0 else 0) or min(scores.values())==best:
                continue
            gold=[m for m,s in scores.items() if s==best]
            if len(gold)>2 or b.fen() in [x["fen"] for x in out]:
                continue
            row=exact_entry(b,gold,"All legal WDL-optimal moves from exact KPvK Syzygy (zeroing clock=0).")
            row["wdl_by_move"]=scores
            out.append(row)
    return out


def teacher_roots(r,sf):
    # Generate fresh legal middlegames from independent seeded playouts.
    # SF screening does not see or query either Meepo binary.
    out={k:[] for k in GROUPS[4:]}
    e=chess.engine.SimpleEngine.popen_uci(sf)
    e.configure({"Threads":1,"Hash":16})
    try:
        for j in range(400):
            if all(len(xs)==6 for xs in out.values()):
                return out
            b=chess.Board()
            target=r.randrange(17,45)
            for ply in range(target):
                if b.is_game_over():
                    break
                if ply<10 or r.random()<.23:
                    opts=moves(b)
                    if ply<6:
                        subset=[m for m in opts if b.piece_type_at(m.from_square) in (1,2)
                                and 1 <= chess.square_file(m.to_square)<=6]
                        opts=subset or opts
                    m=r.choice(opts)
                else:
                    m=e.play(b,chess.engine.Limit(nodes=750),game=("p",j,ply)).move
                b.push(m)
            if b.is_check() or b.outcome(claim_draw=True) or len(b.piece_map())<16:
                continue
            b=chess.Board(b.fen()) # cold roots, no clocks inherited from prior searches
            multi=e.analyse(b,chess.engine.Limit(nodes=12000),game=("screen",j),multipv=2)
            if len(multi)!=2:
                continue
            best=multi[0]["pv"][0]
            cat="quiet_middlegame" if quiet(b,best) else "capture_middlegame" if b.is_capture(best) else ""
            if not cat or len(out[cat])>=6:
                continue
            def cp(score): return max(-1000,min(1000,score.score(mate_score=10000)))
            s=[cp(x["score"].pov(b.turn)) for x in multi]
            if abs(s[0])>350 or s[0]-s[1]<25:
                continue
            # Independently re-evaluate EVERY child at identical fixed work;
            # no invitation to give any competing engine a better evaluation budget.
            vals={}
            for m in moves(b):
                b.push(m)
                info=e.analyse(b,chess.engine.Limit(nodes=64000),game=("label",j,m.uci()))
                vals[m.uci()]=cp(info["score"].pov(not b.turn))
                b.pop()
            peak=max(vals.values())
            gold=sorted(m for m,v in vals.items() if v>=peak-25)
            if (len(gold)>4 or abs(peak)>450 or
                not all(quiet(b,chess.Move.from_uci(m)) if cat=="quiet_middlegame"
                        else b.is_capture(chess.Move.from_uci(m)) for m in gold)):
                continue
            row=exact_entry(b,gold,"SF19 independently assessed each legal child at 64000 nodes; gold within 25 cp of best observed, clipped at +/-1000. Not perfect play.")
            row.update({"child_cp":vals,"playout":j})
            out[cat].append(row)
            print(cat,len(out[cat]),"playout",j,flush=True)
        raise RuntimeError("insufficient teacher labels")
    finally:
        e.quit()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sf",required=True); p.add_argument("--tb",required=True)
    p.add_argument("--out",type=Path,required=True); p.add_argument("--section",choices=["motifs","kpk","teacher","join"],required=True)
    a=p.parse_args()
    r=random.Random(SEED+["motifs","kpk","teacher","join"].index(a.section))
    if a.section=="join":
        groups={}
        for part in ["motifs","kpk","teacher"]:
            groups.update(json.loads((a.out/"diagnostics-{}.json".format(part)).read_text()))
        roots=[]
        for k,num in zip(GROUPS,COUNTS):
            assert len(groups[k])==num
            for i,item in enumerate(groups[k]):
                roots.append({"id":f"{k}-{i+1:02d}","group":k,**item})
        assert len(set(x["fen"] for x in roots))==len(roots)
        data={"seed":SEED,"python_chess":chess.__version__,
              "stockfish_sha256":hashlib.sha256(Path(a.sf).read_bytes()).hexdigest(),
              "kpk_sha256":hashlib.sha256((Path(a.tb)/"KPvK.rtbw").read_bytes()).hexdigest(),"roots":roots}
        dest=a.out/"diagnostics-roots.json"
    else:
        data=motifs(r) if a.section=="motifs" else {"kpk":kpk_roots(r,a.tb)} if a.section=="kpk" else teacher_roots(r,a.sf)
        dest=a.out/f"diagnostics-{a.section}.json"
    dest.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")

if __name__=="__main__":
    main()
