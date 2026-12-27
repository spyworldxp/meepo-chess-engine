#!/usr/bin/env python3
"""Generate a frozen original opening book and play terminal UCI games (Stockfish opponents only)."""
import argparse, concurrent.futures as CF, datetime, gzip, hashlib, io, json, os, random, statistics, sys, time
from pathlib import Path
import chess, chess.engine as E, chess.pgn as P
SEED=2026122720
BASES=['e4 e5 Nf3 Nc6','e4 c5 Nf3 d6','e4 c5 Nf3 Nc6','e4 e6 d4 d5','e4 c6 d4 d5','e4 d6 d4 Nf6','d4 d5 c4 e6','d4 d5 Nf3 Nf6','d4 Nf6 c4 g6','d4 Nf6 c4 e6','c4 e5 Nc3 Nf6','Nf3 d5 g3 Nf6','e4 e5 Bc4 Nf6','d4 d5 c4 c6','c4 c5 Nf3 Nc6','e4 c5 Nc3 Nc6']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canon(b):return ' '.join(b.fen().split()[:4])
def opts(e):
    op={'Threads':1,'Hash':16,'Move Overhead':0,'Skill Level':20,'UCI_LimitStrength':False,'SyzygyPath':'<empty>'};e.configure({k:v for k,v in op.items() if k in e.options})
def _book(w):
    pair,sf,prior=w; rng=random.Random(SEED+pair); base=BASES[pair%len(BASES)]
    with E.SimpleEngine.popen_uci(sf,timeout=30) as t:
        opts(t); assert t.id['name']=='Stockfish 19'
        for attempt in range(100):
            b=chess.Board()
            for san in base.split():b.push_san(san)
            for _ in range(6):
                rs=t.analyse(b,E.Limit(nodes=1800),multipv=5,game=object());best=rs[0]['score'].pov(b.turn).score(mate_score=10000)
                good=[r['pv'][0] for r in rs if best-r['score'].pov(b.turn).score(mate_score=10000)<=65]; b.push(rng.choice(good))
            cp=t.analyse(b,E.Limit(nodes=12000),game=object())['score'].white().score(mate_score=10000)
            if abs(cp)<=65 and canon(b) not in prior: return {'opening_id':pair,'split':('train' if pair<80 else 'validation' if pair<90 else 'test' if pair<100 else 'external'),'base':base,'moves':[m.uci() for m in b.move_stack],'fen':b.fen(),'teacher_white_cp':cp,'attempt':attempt}
        raise RuntimeError(('cannot find balanced opening',pair))
def book(a):
    seen=set();items=[]
    with CF.ProcessPoolExecutor(max_workers=a.lanes) as p:
        for row in p.map(_book,[(i,a.sf,set()) for i in range(116)]):
            if ' '.join(row['fen'].split()[:4]) in seen:row=_book((row['opening_id'],a.sf,seen))
            seen.add(' '.join(row['fen'].split()[:4]));items.append(row)
    assert len(seen)==len(items)==116
    Path(a.book).write_text(json.dumps(items,indent=2)+'\n'); print('book',len(items),digest(a.book),flush=True)
def checkgame(g):
    b=g.board()
    assert not g.errors
    for m in g.mainline_moves():assert m in b.legal_moves; b.push(m)
    outcome=b.outcome(claim_draw=True);assert outcome and outcome.result()==g.headers['Result']
    return (0.5 if outcome.winner is None else int(outcome.winner==(g.headers['MeepoColor']=='white')))
def game(j):
    idx,meep,sf,row,raw,meepo_name,nodes=j; color=(idx%2==0); folder=Path(raw);path=folder/f'G{idx:03}.pgn';tele=folder/f'G{idx:03}.json.gz'
    if path.exists() and tele.exists():return idx,checkgame(P.read_game(path.open()))
    b=chess.Board();g=P.Game();tree=g; name=meepo_name; stamp=datetime.datetime.now(datetime.timezone.utc);g.headers.update({'Event':'Meepo V20 '+folder.name,'Site':'Local Linux research host','Date':stamp.strftime('%Y.%m.%d'),'Round':str(idx+1),'White':name if color else 'Stockfish 19','Black':'Stockfish 19' if color else name,'OpeningID':str(row['opening_id']),'BookPly':str(len(row['moves'])),'MeepoColor':'white' if color else 'black','NodesPerMove':str(nodes),'Threads':'1','HashMiB':'16','Skill':'20','LimitStrength':'false'})
    for u in row['moves']:m=b.parse_uci(u);tree=tree.add_variation(m);b.push(m)
    log=[];start=time.monotonic()
    with E.SimpleEngine.popen_uci(meep,timeout=60) as a,E.SimpleEngine.popen_uci(sf,timeout=60) as s:
        for e in (a,s):opts(e)
        assert s.id['name']=='Stockfish 19'; token=object()
        while not (outcome:=b.outcome(claim_draw=True)):
            assert b.ply()<2000,'aborted; game MUST NOT count';e=a if b.turn==color else s; t=time.monotonic();v=e.play(b,E.Limit(nodes=nodes),game=token,info=E.INFO_BASIC|E.INFO_SCORE); ms=(time.monotonic()-t)*1e3
            assert v.move in b.legal_moves
            log.append({'ply':b.ply()+1,'meepo':b.turn==color,'ms':round(ms,3),'nodes':v.info.get('nodes'),'depth':v.info.get('depth')});tree=tree.add_variation(v.move);b.push(v.move)
    g.headers.update({'Result':outcome.result(),'Termination':outcome.termination.name,'ElapsedSeconds':f'{time.monotonic()-start:.3f}'})
    txt=str(g)+'\n\n'; score=checkgame(P.read_game(io.StringIO(txt))); blob=gzip.compress(json.dumps(log,separators=(',',':')).encode(),mtime=0);tele.with_suffix('.part').write_bytes(blob);tele.with_suffix('.part').replace(tele);path.with_suffix('.part').write_text(txt);path.with_suffix('.part').replace(path);return idx,score
def panel(a):
    raw=Path(a.raw);raw.mkdir(parents=True,exist_ok=True);rows=json.loads(Path(a.book).read_text()); external=a.panel!='train';rows=rows[100:] if external else rows[:100];assert len(rows)==(16 if external else 100)
    args=[(2*i+c,a.meepo,a.sf,r,str(raw),a.name,a.nodes) for i,r in enumerate(rows) for c in (0,1)]
    # Results are reported in real completion order; a terminated error stops, never records a fake draw.
    scores=[];t0=time.monotonic()
    with CF.ProcessPoolExecutor(max_workers=a.lanes) as pool:
        fs=[pool.submit(game,j) for j in args]
        for f in CF.as_completed(fs):
            idx,v=f.result();scores.append(v);n=len(scores)
            if n%5==0 or n==len(args): print(f'completed {n}/{len(args)} W/D/L {scores.count(1)}/{scores.count(0.5)}/{scores.count(0)} elapsed {int(time.monotonic()-t0)}s',flush=True)
    publish=Path(a.publish); publish.mkdir(exist_ok=True,parents=True); agg=[];times={True:[],False:[]}; ds={True:[],False:[]};w=[]
    with gzip.GzipFile(str(publish/f'{a.panel}-pgn.gz'),'wb',mtime=0) as pg:
        for i in range(len(args)):
            path=raw/f'G{i:03}.pgn';g=P.read_game(path.open());w.append(checkgame(g));assert int(g.headers['OpeningID'])==rows[i//2]['opening_id'];assert [m.uci() for m in g.mainline_moves()][:len(rows[i//2]['moves'])]==rows[i//2]['moves'];assert g.headers['MeepoColor']==('white' if i%2==0 else 'black'); pg.write(path.read_bytes()); log=json.loads(gzip.decompress((raw/f'G{i:03}.json.gz').read_bytes()));agg.append(log)
            for s in log:
                times[s['meepo']].append(s['ms']);
                if s['depth'] is not None:ds[s['meepo']].append(s['depth'])
    (publish/f'{a.panel}-telemetry.json.gz').write_bytes(gzip.compress(json.dumps(agg,separators=(',',':')).encode(),mtime=0)); summary={'panel':a.panel,'games':len(w),'pairs':len(rows),'wins':w.count(1),'draws':w.count(.5),'losses':w.count(0),'unfinished':0,'nodes_per_move':a.nodes,'threads':1,'hash_mib':16,'sf19_strength_limiter':False,'skill':20,'tablebases':False,'book_sha256':digest(a.book),'meepo_sha256':digest(a.meepo),'stockfish_sha256':digest(a.sf),'median_response_ms':{k:statistics.median(times[s]) for k,s in [('meepo',True),('stockfish',False)]},'median_reported_depth':{k:statistics.median(ds[s]) if ds[s] else None for k,s in [('meepo',True),('stockfish',False)]},'moves_logged':sum(map(len,agg))};(publish/f'{a.panel}-summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('book','panel'));p.add_argument('--sf',required=True);p.add_argument('--book',required=True);p.add_argument('--lanes',type=int,default=4,choices=range(1,5));p.add_argument('--meepo');p.add_argument('--raw');p.add_argument('--publish');p.add_argument('--name',default='Meepo stable 1113e0d');p.add_argument('--panel',choices=('train','stable','candidate'),default='train');p.add_argument('--nodes',type=int,default=16000); a=p.parse_args();(book if a.mode=='book' else panel)(a)
