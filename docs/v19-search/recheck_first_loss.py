#!/usr/bin/env python3
"""Post-panel recheck of the first V18 timed loss's opening collapse.
This did not inform the frozen V19 code or match selection."""
import argparse,gzip,json
import chess,chess.engine
from diagnose import configure,score
p=argparse.ArgumentParser()
for k in ['teacher','games','output']:p.add_argument(k)
a=p.parse_args()
g=json.load(gzip.open(a.games))['games'][12]
assert g['candidate_color']=='white' and g['candidate_score']==0
b=chess.Board()
for m in g['opening'].split():b.push_uci(m)
report=[]
with chess.engine.SimpleEngine.popen_uci(a.teacher) as eng:
    configure(eng)
    for mv in g['moves']:
        m=chess.Move.from_uci(mv)
        if b.turn:
            best=score(eng,b,512000)
            played=best if best['move']==mv else score(eng,b,512000,[m])
            report.append(dict(ply=b.ply(),san=b.san(m),fen=b.fen(),best=best,played=played,
                               regret=best['cp']-played['cp']))
            if len(report)>=8:break
        b.push(m)
with open(a.output,'x') as f:json.dump(dict(nodes=512000,game_index=12,moves=report),f,indent=2)
for r in report:print(r['ply'],r['san'],r['best'],r['played'],r['regret'])
