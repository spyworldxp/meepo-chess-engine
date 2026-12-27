"""Independent deterministic legal random opening panel, filtered only by the full Stockfish teacher."""
import argparse, json, random
from pathlib import Path
import chess, chess.engine
ap=argparse.ArgumentParser()
ap.add_argument("stockfish"); ap.add_argument("output",type=Path)
args=ap.parse_args()
r=random.Random(0x5a6104c3); rows=[]; unique=set(); attempts=0
with chess.engine.SimpleEngine.popen_uci(args.stockfish) as sf:
    sf.configure({"Threads":1,"Hash":16})
    while len(rows)<100:
        b=chess.Board(); attempts+=1; line=[]
        for _ in range(r.choice((9,10,11,12))):
            lm=sorted(b.legal_moves,key=lambda m:m.uci())
            if not lm: break
            m=r.choice(lm); line.append(m.uci()); b.push(m)
        k=b.epd()
        if b.is_game_over() or b.is_check() or k in unique: continue
        sf.configure({"Clear Hash":None})
        s=sf.analyse(b,chess.engine.Limit(nodes=8192))["score"].white().score()
        if s is None or abs(s)>90: continue
        rows.append({"fen":b.fen(),"line":" ".join(line),"teacher_white_cp":s}); unique.add(k)
args.output.mkdir(parents=True,exist_ok=True)
(args.output/"panel.json").write_text(json.dumps({"seed":"0x5a6104c3","attempts":attempts,"openings":rows},indent=2)+"\n")
(args.output/"panel.epd").write_text("\n".join(" ".join(r["fen"].split()[:4]) for r in rows)+"\n")
