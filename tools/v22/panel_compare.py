#!/usr/bin/env python3
"""Independently replay archived panels, rederive results and paired uncertainty."""
import argparse, collections, gzip, io, itertools, json, math, random, statistics, hashlib
from pathlib import Path
import chess, chess.pgn
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def paired(a,b,seed):
    n=len(a)//2;assert n and n==len(b)//2
    change=[((a[2*i]-b[2*i])+(a[2*i+1]-b[2*i+1]))/2 for i in range(n)]
    obs=statistics.mean(change);rng=random.Random(seed);sample=sorted(100*sum(rng.choices(change,k=n))/n for _ in range(25000))
    # Also show a two-sided paired randomization diagnostic: 2^16 sign assignments on paired opening scores.
    nonzero=[v for v in change if v];p=(sum(abs(sum(v*s for v,s in zip(nonzero,signs))/n)>=abs(obs)-1e-12 for signs in itertools.product((-1,1),repeat=len(nonzero)))/(2**len(nonzero))) if len(nonzero)<=18 else None
    return {'delta_percentage_points':100*obs,'opening_cluster_bootstrap_95_percentile_pp':[sample[624],sample[24375]],'illustrative_exact_sign_flip_p_two_sided':p,'more_by_game':sum(x>y for x,y in zip(a,b)),'same_by_game':sum(x==y for x,y in zip(a,b)),'fewer_by_game':sum(x<y for x,y in zip(a,b)),'more_by_opening':sum(x>0 for x in change),'same_by_opening':change.count(0),'fewer_by_opening':sum(x<0 for x in change),'opening_pair_delta_fractions':change}
def verify(d,tag,mode,roots):
    key=f'{tag}-{mode}';p=d/f'{key}-pgn.gz';te=d/f'{key}-telemetry.json.gz';s=json.loads((d/f'{key}-summary.json').read_text());t=json.loads(gzip.decompress(te.read_bytes()));assert digest(p)==s['pgn_sha256'] and digest(te)==s['telemetry_sha256'] and len(t)==2*len(roots)
    header='16000 nodes/move' if mode=='nodes' else '50 ms/move';a=[];terms=collections.Counter();stamps=[];runids=set()
    with gzip.open(p,'rt') as f:
        for i in range(2*len(roots)):
            g=chess.pgn.read_game(f);r=roots[i//2];assert g and not g.errors and g.headers['OpeningId']==str(i//2) and g.headers['MeepoColor']==('white' if i%2==0 else 'black') and g.headers['Resource']==header and g.headers['Skill']=='20' and g.headers['LimitStrength']=='false'
            color=not i%2;assert g.headers['White' if color else 'Black']=='Meepo '+tag and g.headers['Black' if color else 'White']=='Stockfish 19';b=g.board();moves=list(g.mainline_moves());book=r['moves']
            assert [m.uci() for m in moves[:len(book)]]==book and len(t[i])==len(moves)-len(book)
            for pl,m in enumerate(moves,1):
                assert m in b.legal_moves
                if pl>len(book):
                    row=t[i][pl-len(book)-1];assert row['ply']==pl and row['ms']>=0 and row['meepo']==(b.turn==color)
                b.push(m)
                if pl==len(book):assert b.fen()==r['fen']
            out=b.outcome(claim_draw=True);assert out and out.result()==g.headers['Result'] and out.termination.name==g.headers['Termination'];terms[out.termination.name]+=1
            a.append(.5 if out.winner is None else int(out.winner==color));runids.add(g.headers['RunId'])
        assert chess.pgn.read_game(f) is None
    assert len(runids)==1 and a==s['per_match_scores'] and (a.count(1),a.count(.5),a.count(0))==(s['wins'],s['draws'],s['losses']) and dict(terms)==s['terminations'];return a,s
def main(d):
    book=d/'openings.json';data=json.loads(book.read_text());book_count=len(data['roots']);n=json.loads((d/'candidate-nodes-summary.json').read_text())['opening_pairs'];assert n in (6,25);rows=data['roots'][:n];result={'preregistered_openings':book_count,'played_openings':n,'opening_book_sha256':digest(book),'sampling_unit':'whole opening pair in matched arms; bootstrap illustrative, small finite panel','bootstrap_draws':25000,'modes':{},'total_legally_replayed_games':0};assert book_count==25 and data['overlap_with_prior']==0
    for mi,mode in enumerate(['nodes','time']):
        a,c=verify(d,'candidate',mode,rows);b,s=verify(d,'stable',mode,rows)
        for z in [c,s]:assert z['sf_sha256']==data['stockfish_sha256'] and z['book_sha256']==digest(book)
        sc=paired(a,b,6021+mi);wins=paired([int(x==1) for x in a],[int(x==1) for x in b],6023+mi)
        result['modes'][mode]={'scores':sc,'outright_wins':wins,'candidate_wdl':[a.count(1),a.count(.5),a.count(0)],'stable_wdl':[b.count(1),b.count(.5),b.count(0)],'stable_to_candidate_transition_counts':dict(sorted(collections.Counter('LDW'[int(v*2)]+'->'+'LDW'[int(w*2)] for v,w in zip(b,a)).items()))}
        result['total_legally_replayed_games']+=4*n
    result['match_side_of_expansion_gate']=all(v['scores']['opening_cluster_bootstrap_95_percentile_pp'][0]>0 and v['outright_wins']['delta_percentage_points']>=0 for v in result['modes'].values())
    result['target_90pct_outright_attained_in_both']=all(v['candidate_wdl'][0]/(2*n)>=.9 for v in result['modes'].values())
    (d/'results-paired.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({k:result[k] for k in ['total_legally_replayed_games','match_side_of_expansion_gate','target_90pct_outright_attained_in_both']}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);main(p.parse_args().directory)
