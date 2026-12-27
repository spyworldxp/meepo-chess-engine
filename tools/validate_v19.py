#!/usr/bin/env python3
"""Replay archived V19 panel without an engine or the original machine."""
import gzip,json,sys
from collections import Counter
from pathlib import Path
import chess,chess.pgn
root=Path(__file__).resolve().parents[1]/'docs/v19-search'
book=[x.strip() for x in (root/'openings.txt').read_text().splitlines() if x.strip() and not x.startswith('#')]
tables=json.loads((root/'matches/summary.json').read_text())
assert len(book)==len(set(book))==8 and len(tables)==7
total=0
for name,summary in sorted(tables.items()):
    rd=json.loads(gzip.decompress((root/f'matches/{name}.json.gz').read_bytes()))
    assert len(rd['games'])==16
    assert rd['thread_setting']==1 and rd['hash_mib']==16
    assert (rd['nodes_per_move'],rd['ms_per_move'])==((16000,None) if name.endswith('16kn') else (None,50))
    if 'sf19' in name:assert rd['reference_sha256']=='0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19'
    outcomes=Counter();pairs=Counter()
    with (root/f'matches/{name}.pgn').open() as pgn:
        for i,record in enumerate(rd['games']):
            displayed=chess.pgn.read_game(pgn)
            assert displayed and not displayed.errors
            assert record['opening']==book[i//2] and record['candidate_color']==('white' if i%2==0 else 'black')
            expected=record['opening'].split()+record['moves']
            assert [m.uci() for m in displayed.mainline_moves()]==expected
            board=chess.Board()
            for token in expected:board.push_uci(token)
            assert board.ply()==record['plies'] and board.ply()<=300
            assert len(record['candidate'])+len(record['reference'])==len(record['moves'])
            result=board.result(claim_draw=True)
            assert result==displayed.headers['Result']==record['result']
            winner=board.outcome(claim_draw=True)
            score=None if winner is None else (0.5 if winner.winner is None else int(winner.winner==(record['candidate_color']=='white')))
            assert record['candidate_score']==score
            if winner is None:assert board.ply()==300
            outcomes[{0:'losses',.5:'draws',1:'wins',None:'unfinished'}[score]]+=1
            pairs[record['opening'],record['candidate_color']]+=1
        assert chess.pgn.read_game(pgn) is None
    assert len(pairs)==16 and set(pairs.values())=={1}
    for k in ('wins','draws','losses','unfinished'):assert outcomes[k]==rd[k]==summary[k]
    print(name,dict(outcomes));total+=len(rd['games'])
assert total==112
print('112/112 PGN and JSON games agree with independent legal outcome replay.')
