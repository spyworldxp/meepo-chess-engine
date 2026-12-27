"""Compare classically evaluated Stage 6 Threads=1 with the independently built, pinned Stage 4."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import chess
import chess.engine
from bench import POSITIONS

ORIGINAL_SHA = "d4675b91e000933e88a7d5dd4aba606cce90b2ee7076d490b973d15f45de906e"

def run(exe, board, depth, stage):
    engine = chess.engine.SimpleEngine.popen_uci(str(exe.resolve()), timeout=30)
    try:
        opts={'Hash':16}
        if stage==6:
            opts.update(Threads=1,UseNNUE=False)
        engine.configure(opts)
        r=engine.play(board,chess.engine.Limit(depth=depth), info=chess.engine.INFO_ALL)
        return (r.move.uci(),r.info['score'].pov(board.turn).score(mate_score=30000),
                r.info['depth'],r.info['nodes'])
    finally:
        engine.quit()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['stage4','stage6','output']: p.add_argument(n,type=Path)
    a=p.parse_args(); assert hashlib.sha256(a.stage4.read_bytes()).hexdigest()==ORIGINAL_SHA
    records=[]
    for name,fen in POSITIONS+[
        ('tactic','7k/5Q2/6K1/8/8/8/8/8 w - - 0 1'),
        ('promotion','7k/P7/8/8/8/8/7p/K7 w - - 0 1'),
        ('ep','8/2k5/8/3pP3/8/6K1/P7/8 w - d6 0 10')]:
        board=chess.Board(fen)
        for d in (4,6):
            baseline=run(a.stage4,board,d,4); candidate=run(a.stage6,board,d,6)
            records.append(dict(position=name,fen=fen,depth=d, baseline=baseline,candidate=candidate))
    data=dict(columns=['best','stm_score_mate_equivalent','depth','nodes'],
              baseline_sha256=ORIGINAL_SHA,candidate_sha256=hashlib.sha256(a.stage6.read_bytes()).hexdigest(),
              records=records, exact_matches=sum(r['baseline']==r['candidate'] for r in records))
    a.output.write_text(json.dumps(data,indent=2)+'\n')
    print(f"{data['exact_matches']} / {len(records)} matched including nodes")
