"""Replay each move independently and check a full, exactly color-balanced panel."""
import argparse, collections, json, statistics
from pathlib import Path
import chess, chess.pgn
def main(directory):
    allowed=set(Path(__file__).with_name("panel.epd").read_text().splitlines())
    openings={}; lengths=[]; outcomes=collections.Counter(); wdl=collections.Counter()
    with (directory/"games.pgn").open() as f:
        while (g:=chess.pgn.read_game(f)) is not None:
            assert not g.errors
            b=g.board(); k=b.epd()
            assert k in allowed,k
            h=g.headers; meepo_white=h["White"].startswith("Meepo-stage")
            assert set([h["White"],h["Black"]])=={"Stockfish19","Meepo-stage"+("4" if directory.name=="baseline" else "5")}
            cs=openings.setdefault(k,set()); assert meepo_white not in cs;cs.add(meepo_white)
            moves=list(g.mainline_moves())
            for m in moves:
                assert b.is_legal(m); b.push(m)
            assert b.ply()-g.board().ply()==len(moves)
            # Verify ending independently, never accepting a timeout/illegal result.
            out=b.outcome(claim_draw=True)
            if out is None:
                assert h["Result"]=="1/2-1/2" and b.fullmove_number>=200
                reason="200-move cap"
            else:
                assert out.result()==h["Result"],(out,h)
                reason=out.termination.name
            outcomes[reason]+=1; lengths.append(len(moves))
            wdl["D" if h["Result"]=="1/2-1/2" else ("W" if meepo_white==(h["Result"]=="1-0") else "L")]+=1
    assert len(lengths)==200 and len(openings)==100 and all(len(s)==2 for s in openings.values())
    print(json.dumps(dict(games=len(lengths),distinct_paired_openings=len(openings),W=wdl["W"],D=wdl["D"],L=wdl["L"],endings=dict(outcomes),median_new_plies=statistics.median(lengths),plies=sum(lengths)),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);main(p.parse_args().directory)
