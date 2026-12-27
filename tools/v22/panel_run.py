#!/usr/bin/env python3
"""Run Stockfish-only V22 comparisons. Detached engine process pair per game.
Requires python-chess (1.999 / chess 1.11.2). CPU IDs may be set to fit machine.
"""
import re
import argparse, concurrent.futures as cf, datetime, gzip, hashlib, io, json, os, platform, statistics as st, time
from pathlib import Path
import chess, chess.engine as E, chess.pgn as P
SFSHA='0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19'
STABLESHA='ac5f8619f39f7e5a0f171b46547ad7969b7deafe2dccfb08b98ae7714126d8ed'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jwrite(p,obj):p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def group(i):return 'white' if not i%2 else 'black'
def outcome_score(g,row,i):
    b=g.board(); assert not g.errors and g.headers['OpeningId']==str(row['id']) and g.headers['MeepoColor']==group(i)
    moves=list(g.mainline_moves());assert [m.uci() for m in moves[:len(row['moves'])]]==row['moves']
    for m in moves:assert m in b.legal_moves;b.push(m)
    o=b.outcome(claim_draw=True);assert o and g.headers['Result']==o.result() and g.headers['Termination']==o.termination.name
    return .5 if o.winner is None else int(o.winner==(group(i)=='white'))
def game(j):
    i,row,tag,mode,path,sf,root,core,manifest=j
    os.sched_setaffinity(0,{core});raw=Path(root)/f'{tag}-{mode}';raw.mkdir(exist_ok=True,parents=True)
    pg=raw/f'G{i:02}.pgn';te=raw/f'G{i:02}.json.gz'
    if pg.exists() and te.exists():
        with pg.open() as f:g=P.read_game(f)
        assert g.headers['RunId']==manifest
        return outcome_score(g,row,i)
    white=not i%2;name='Meepo '+tag;g=P.Game();b=g.board();tree=g;stamp=datetime.datetime.now(datetime.timezone.utc)
    g.headers.update(dict(Event=f'Meepo V22 frozen {mode}',Site='local research system',Date=stamp.strftime('%Y.%m.%d'),Round=str(i+1),White=name if white else 'Stockfish 19',Black='Stockfish 19' if white else name,OpeningId=str(row['id']),BookPly=str(len(row['moves'])),MeepoColor=group(i),Threads='1',HashMiB='16',LimitStrength='false',Skill='20',Resource=('16000 nodes/move' if mode=='nodes' else '50 ms/move'),PinnedCpu=str(core),RunId=manifest))
    for u in row['moves']:m=b.parse_uci(u);tree=tree.add_variation(m);b.push(m)
    assert b.fen()==row['fen'];t0=time.monotonic();log=[]
    with E.SimpleEngine.popen_uci(path,timeout=30,env={**os.environ,"MEEPO_THREAT_STATS":"1"} if tag=="candidate" else None) as m,E.SimpleEngine.popen_uci(sf,timeout=30) as s:
        assert s.id['name']=='Stockfish 19'
        s.configure({'Threads':1,'Hash':16,'Move Overhead':0,'Skill Level':20,'UCI_LimitStrength':False,'SyzygyPath':'<empty>'})
        m.configure({'Hash':16,'Move Overhead':0})
        lim=E.Limit(nodes=16000) if mode=='nodes' else E.Limit(time=.05);token=object()
        while not (o:=b.outcome(claim_draw=True)):
            if b.ply()>=2000:raise RuntimeError('nonterminal game aborted; NOT a draw')
            is_meepo=b.turn==white;e=m if is_meepo else s;t=time.monotonic();r=e.play(b,lim,info=E.INFO_BASIC|E.INFO_SCORE,game=token);ms=(time.monotonic()-t)*1000
            assert r.move in b.legal_moves
            inf=r.info;log.append(dict(ply=b.ply()+1,meepo=is_meepo,ms=round(ms,3),nodes=inf.get('nodes'),depth=inf.get('depth'),info_ms=round(inf['time']*1000,2) if 'time' in inf else None))
            if is_meepo and tag=='candidate':
                match=re.fullmatch(r'threat-proof visits (\d+) proofs (\d+) vetoes (\d+) total-nodes (\d+)',inf.get('string',''))
                if not match:raise RuntimeError(('missing V22 proof telemetry',inf))
                visits,proofs,vetoes,total=map(int,match.groups())
                assert 0<=vetoes<=proofs and visits<=min(4096,2000 if mode=='nodes' else 4096) and visits<=total
                if mode=='nodes':assert total<=16000
                log[-1].update(threat_visits=visits,threat_proofs=proofs,threat_vetoes=vetoes,actual_total_nodes=total)
            tree=tree.add_variation(r.move);b.push(r.move)
    g.headers.update(Result=o.result(),Termination=o.termination.name,ElapsedSeconds=f'{time.monotonic()-t0:.3f}')
    txt=str(g)+'\n\n';score=outcome_score(P.read_game(io.StringIO(txt)),row,i);assert len(log)==b.ply()-len(row['moves'])
    pt=pg.with_suffix('.part');tt=te.with_suffix('.part');pt.write_text(txt);tt.write_bytes(gzip.compress(json.dumps(log,separators=(',',':')).encode(),mtime=0));tt.replace(te);pt.replace(pg)
    return score
def batch(job):
    return [game(g) for g in job]
def main(a):
    roots=json.loads(Path(a.book).read_text())['roots'][:a.pairs];assert a.pairs in (6,25) and len(roots)==a.pairs and all(r['id']==i for i,r in enumerate(roots))
    sfsha=sha(a.sf);ssha=sha(a.stable);assert sfsha==SFSHA and (ssha==STABLESHA or a.allow_rebuild)
    raw=Path(a.raw);raw.mkdir(exist_ok=True,parents=True)
    cores=[int(x) for x in a.cores.split(',')];assert 1<=len(cores)<=4 and len(set(cores))==len(cores)
    mode='time' if a.stage=='time-both' else 'nodes'
    sides=['stable','candidate'] if a.stage=='time-both' else [a.stage.split('-')[1]];sigs={};paths={'stable':a.stable,'candidate':a.candidate}
    for tag in sides:
        if tag=='candidate':assert a.candidate and a.commit and len(a.commit)>=7
        data=dict(build=tag,source='1113e0da0fbafdc4d8f8b32caa4376baccf7aa81' if tag=='stable' else a.commit,mode=mode,book_sha256=sha(a.book),sf_sha256=sfsha,meepo_sha256=sha(paths[tag]),python_chess=chess.__version__,platform=platform.machine(),cores=cores,threads=1,hash_mib=16,ponder=False,tablebases=False,skill=20,limit_strength=False)
        sigs[tag]=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest();p=raw/f'{tag}-{mode}-manifest.json'
        if p.exists():assert json.loads(p.read_text())==data
        else:jwrite(p,data)
    t0=time.monotonic();print('started',a.stage,'with frozen runs',sigs,flush=True)
    # Each worker has one physical CPU. Keep both build arms of a matched game on that same core.
    # Adjacent openings alternate build order; colors within each opening also alternate.
    lanes=[[] for _ in cores]
    for i in range(2*len(roots)):
        which=i%len(cores);core=cores[which];order=sides[::-1] if ((i//2+i%2)%2) else sides
        lanes[which].append([(i,roots[i//2],tag,mode,paths[tag],a.sf,a.raw,core,sigs[tag]) for tag in order])
    done=0
    with __import__('contextlib').ExitStack() as ctx:
        pools=[ctx.enter_context(cf.ProcessPoolExecutor(max_workers=1)) for _ in cores]
        fs=[pool.submit(batch,item) for pool,lane in zip(pools,lanes) for item in lane]
        for f in cf.as_completed(fs):
            done+=len(f.result());print('completed',done,'/',2*len(roots)*len(sides),'games; elapsed',round(time.monotonic()-t0,1),'s',flush=True)
    for tag in sides:publish(tag,mode,roots,raw,Path(a.publish))
def publish(tag,mode,roots,raw,pub):
    pub.mkdir(exist_ok=True,parents=True);key=f'{tag}-{mode}';base=raw/key;scores=[];logs=[];games=[];terms={};times=[[],[]];nodes=[[],[]];depths=[[],[]];uci=[[],[]];samples={}
    for i in range(2*len(roots)):
        pg=(base/f'G{i:02}.pgn').read_text();g=P.read_game(io.StringIO(pg));v=outcome_score(g,roots[i//2],i);scores.append(v);games.append(pg)
        assert (g.headers['White'] if group(i)=='black' else g.headers['Black'])=='Stockfish 19'
        term=g.headers['Termination'];terms[term]=terms.get(term,0)+1
        lg=json.loads(gzip.decompress((base/f'G{i:02}.json.gz').read_bytes()));logs.append(lg);b=g.board()
        for n,m in enumerate(g.mainline_moves(),1):
            if n>len(roots[i//2]['moves']):
                r=lg[n-len(roots[i//2]['moves'])-1];assert r['ply']==n and r['meepo']==(b.turn==(group(i)=='white'))
                j=int(not r['meepo']);times[j].append(r['ms'])
                for dest,src in [(nodes,'nodes'),(depths,'depth'),(uci,'info_ms')]:
                    if r[src] is not None:dest[j].append(r[src])
            b.push(m)
        assert len(lg)==b.ply()-len(roots[i//2]['moves'])
    for suffix,content in [('pgn.gz',''.join(games).encode()),('telemetry.json.gz',json.dumps(logs,separators=(',',':')).encode())]:
        (pub/f'{key}-{suffix}').write_bytes(gzip.compress(content,mtime=0))
    for j,name in enumerate(['meepo','stockfish']):
        tm=sorted(times[j]);samples[name]=dict(moves=len(tm),response_ms_median=st.median(tm),response_ms_p95=tm[int(.95*(len(tm)-1))],response_ms_max=max(tm),responses_over_60ms=sum(x>60 for x in tm),median_last_uci_depth=st.median(depths[j]) if depths[j] else None,median_last_uci_nodes=st.median(nodes[j]) if nodes[j] else None,median_last_uci_info_ms=st.median(uci[j]) if uci[j] else None,uci_lines_with_depth=len(depths[j]))
    manifest=json.loads((raw/f'{key}-manifest.json').read_text());s=dict(**manifest,games=len(scores),opening_pairs=len(roots),wins=scores.count(1),draws=scores.count(.5),losses=scores.count(0),outright_win_pct=100*scores.count(1)/len(scores),score_pct=100*sum(scores)/len(scores),per_match_scores=scores,terminations=terms,samples=samples,pgn_sha256=sha(pub/f'{key}-pgn.gz'),telemetry_sha256=sha(pub/f'{key}-telemetry.json.gz'));jwrite(pub/f'{key}-summary.json',s);print(key,'complete and legally replayed',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('nodes-stable','nodes-candidate','time-both'),required=True)
    for k in ['sf','stable','book','raw','publish']:p.add_argument('--'+k,required=True)
    p.add_argument('--candidate');p.add_argument('--commit');p.add_argument('--cores',default='0,2');p.add_argument('--pairs',type=int,choices=(6,25),required=True);p.add_argument('--allow-rebuild',action='store_true');main(p.parse_args())
