#!/usr/bin/env python3
"""Independent replay of published panels (no runner or label code imported)."""
import argparse,collections, gzip,hashlib,json, pathlib,re,subprocess
import chess,chess.pgn

def h(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def key(f):return ' '.join(f.split()[:4])
def audit(root, specified):
    book=json.loads((root/'openings.json').read_bytes());assert len(book)==len({key(x['fen']) for x in book})==116
    for i,r in enumerate(book):
        assert i==r['opening_id'] and abs(r['teacher_white_cp'])<=65
        b=chess.Board()
        for s in r['moves']:b.push_uci(s)
        assert b.fen()==r['fen'] and b.ply()==10 and not b.is_game_over(claim_draw=True)
    result={}
    for panel in specified:
        pgn=root/(panel+'-pgn.gz'); tel=root/(panel+'-telemetry.json.gz'); summary=json.loads((root/(panel+'-summary.json')).read_bytes()); logs=json.loads(gzip.decompress(tel.read_bytes()));scores=collections.Counter();ends=collections.Counter();games=[]; total=totalms=0
        with gzip.open(pgn,'rt') as stream:
            while (g:=chess.pgn.read_game(stream)) is not None:
                assert not g.errors; i=len(games);j=int(g.headers['OpeningID']);iswhite=i%2==0; idx=i//2+(0 if panel=='train' else 100); assert j==idx and (g.headers['MeepoColor']=='white')==iswhite
                assert g.headers['Black' if iswhite else 'White']=='Stockfish 19'; b=chess.Board(); moves=[]; log=logs[i]
                for m in g.mainline_moves():
                    assert b.is_legal(m);moves.append(m.uci());b.push(m)
                    if b.ply()>10:
                        s=log[b.ply()-11];assert s['ply']==b.ply() and s['ms']>=0 and s['meepo']==(b.turn!=iswhite); totalms+=s['ms']
                assert moves[:10]==book[j]['moves'] and len(log)==len(moves)-10; total+=len(log)
                e=b.outcome(claim_draw=True);assert e and e.result()==g.headers['Result'] and e.termination.name==g.headers['Termination'];ends[e.termination.name]+=1
                scores['draws' if e.winner is None else 'wins' if e.winner==iswhite else 'losses']+=1; games.append((j,iswhite))
        assert len(games)==len(set(games))==len(logs)==summary['games']==(200 if panel=='train' else 32);assert all(scores[k]==summary[k] for k in ('wins','draws','losses'));assert summary['unfinished']==0 and total==summary['moves_logged'];result[panel]=dict(games=len(games),color_swapped_pairs=len(games)//2,logged_nonbook_plies=total,recorded_response_seconds=round(totalms/1000,2),terminations=dict(ends),wdl=[scores[k] for k in ('wins','draws','losses')],pgn_sha256=h(pgn),telemetry_sha256=h(tel))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=pathlib.Path);p.add_argument('panels',nargs='+',choices=('train','stable','candidate'));p.add_argument('--out',type=pathlib.Path);a=p.parse_args(); s=json.dumps(audit(a.root,a.panels),indent=2)+'\n';print(s);a.out and a.out.write_text(s)
