"""Post-match exploratory phase diagnosis. Never used for tuning or promotion.
Only candidate-vs-SF19 losses. Take first two per color from fixed-node games.
SF19 scores are finite-budget estimates, not proofs of a blunder or its cause.
"""
import argparse, gzip, hashlib, json
from pathlib import Path
import chess, chess.engine as E, chess.pgn

def run(d,sf):
    games=[]
    with gzip.open(d/'candidate-nodes-pgn.gz','rt') as f:
        while (g:=chess.pgn.read_game(f)) is not None:games.append(g)
    stats = json.loads(gzip.decompress((d/'candidate-nodes-telemetry.json.gz').read_bytes()))
    book = json.loads((d/'openings.json').read_text())['roots']
    chosen=[];used={True:0,False:0}
    for i,g in enumerate(games):
        color=g.headers['MeepoColor']=='white'
        if g.headers['Result']!=('0-1' if color else '1-0') or used[color]>=2:continue
        used[color]+=1;chosen.append((i,g,color))
    assert len(chosen)==4
    out={'scope':'exploratory, not holdout evidence; first two fixed-node V22 losses each color in published order; no time-arm analysis',
         'criterion':'first played Meepo move with SF root >= -150 cp and played child <= -300 cp, estimated drop >=150 cp, Meepo perspective. Not all losing games satisfy this.',
         'sf_sha256':hashlib.sha256(Path(sf).read_bytes()).hexdigest(),'rows':[]}
    with E.SimpleEngine.popen_uci(sf) as e:
        assert e.id['name']=='Stockfish 19'
        e.configure({'Threads':1,'Hash':16,'Skill Level':20,'UCI_LimitStrength':False,'SyzygyPath':'<empty>'})
        def ev(b,c,n):
            info=e.analyse(b,E.Limit(nodes=n),game=object());sc=info['score'].pov(c)
            return dict(cp=max(-1000,min(1000,sc.score(mate_score=10000))),mate=sc.mate(),
                        pv=[v.uci() for v in info.get('pv',[])[:10]],depth=info.get('depth'))
        for i,g,color in chosen:
            board=g.board();moves=list(g.mainline_moves());offset=len(book[i//2]['moves']);traces=[]
            for j,m in enumerate(moves):
                if j>=offset and board.turn==color:
                    fen=board.fen();san=board.san(m);before=ev(board,color,32000)
                    board.push(m)
                    if board.is_game_over(claim_draw=True):board.pop();break
                    after=ev(board,color,32000);row=stats[i][j-offset]
                    assert row['meepo'] and row['ply']==j+1
                    trace=dict(ply=j+1,fen=fen,move=san,move_uci=m.uci(),candidate_visits=row['threat_visits'],
                               candidate_proofs=row['threat_proofs'],candidate_vetoes=row['threat_vetoes'],
                               before_cp=before['cp'],after_cp=after['cp'],after_teacher_mate=after['mate'])
                    traces.append(trace);board.pop()
                    if before['cp']>=-150 and after['cp']<=-300 and before['cp']-after['cp']>=150:break
                board.push(m)
            item={'game_index':i,'color':'white' if color else 'black','screened_meepo_turns':len(traces),'screened_turns':traces,'event':None}
            if traces:
                z=traces[-1]
                if z['before_cp']>=-150 and z['after_cp']<=-300 and z['before_cp']-z['after_cp']>=150:
                    b=chess.Board(z['fen']);reference=ev(b,color,128000);alt=b.parse_uci(reference['pv'][0]);played=b.parse_uci(z['move_uci'])
                    result=dict(z, reference_move=b.san(alt), reference_move_uci=alt.uci(), reference_root=reference)
                    for k,v in [('reference',alt),('played',played)]:
                        n=b.copy();n.push(v);result[k+'_child']=ev(n,color,128000)
                    result['confirmed_child_gap_cp']=result['reference_child']['cp']-result['played_child']['cp']
                    item['event']=result
            out['rows'].append(item)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--sf',required=True)
    a=p.parse_args();result=run(a.dir,a.sf);(a.dir/'loss-samples.json').write_text(json.dumps(result,indent=2)+'\n')
    for r in result['rows']:
        e=r['event'];print(r['game_index'],r['color'],{k:e[k] for k in ['move','reference_move','confirmed_child_gap_cp','candidate_proofs']} if e else 'no qualifying crossing')
