"""Construct V24 distillation positions and a fresh locked arena book before training."""
import argparse, collections, hashlib, json, random, sys
from pathlib import Path
import chess, chess.engine, chess.pgn
CORE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(CORE/'training'))
from prepare import key
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,data):p.write_text(json.dumps(data,indent=2)+'\n')
def run(sf,out):
    out.mkdir(parents=True,exist_ok=True)
    src=CORE/'validation/stage6/final/nodes-t2/games.pgn'
    sources={}; seen_games=set(); prior_roots=set()
    with src.open() as f:
        while (g:=chess.pgn.read_game(f)) is not None:
            assert not g.errors
            b=g.board(); root=b.epd(); prior_roots.add(key(b.fen())); gid=str(len(seen_games)+1)
            assert gid not in seen_games; seen_games.add(gid)
            pol={'1-0':1,'0-1':-1,'1/2-1/2':0}[g.headers['Result']]
            for ply,m in enumerate(g.mainline_moves(),1):
                assert m in b.legal_moves; b.push(m)
                if not b.is_game_over(claim_draw=True) and ply>=3 and not b.is_check():
                    sources.setdefault(root,[]).append((b.fen(),gid,ply,pol*(1 if b.turn else -1)))
    assert len(sources)==100 and len(seen_games)==200
    rng=random.Random(240001); opens=sorted(sources); rng.shuffle(opens)
    res=[]; used=set(); train_refs=set(); forbidden=set(); roots_per_split={}
    for start,n,split,row_cap in [(0,10,'test',256),(10,10,'validation',256),(20,80,'train',2048)]:
        groups=opens[start:start+n]; roots_per_split[split]=len(groups); rows=[]
        entire={key(fen) for g in groups for fen,_,_,_ in sources[g]}
        for group in groups:
            candidates=sources[group].copy();rng.shuffle(candidates)
            groupid=hashlib.sha256(group.encode()).hexdigest()[:16]
            for fen,gid,ply,wdl in candidates:
                k=key(fen)
                if k in forbidden or k in used:continue
                rows.append(dict(id=hashlib.sha256(fen.encode()).hexdigest()[:20],fen=fen,group=groupid,split=split,game=gid,ply=ply,observed_wdl=wdl))
                used.add(k)
        rng.shuffle(rows); rows=rows[:row_cap]; assert len(rows)==row_cap
        train_refs.update(key(r['fen']) for r in rows); res.extend(rows); forbidden.update(entire)
    assert len({r['id'] for r in res})==len(res)==2560
    for x,y in [('train','validation'),('train','test'),('validation','test')]:
        for attr in ('group','game'):
            assert not {r[attr]for r in res if r['split']==x}&{r[attr]for r in res if r['split']==y}
    tmp=out/'positions.partial';tmp.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n'for r in res));tmp.replace(out/'positions.jsonl')
    # New color-paired test openings independent of the dataset. No test score used for checkpoint selection.
    rng=random.Random(240002);arena=[];used_epd=set();attempts=0;blocked=forbidden|prior_roots
    with chess.engine.SimpleEngine.popen_uci(sf) as eng:
        eng.configure({'Hash':16,'Threads':1})
        while len(arena)<100:
            b=chess.Board(); trail=[];attempts+=1
            for i in range(rng.randint(10,14)):
                if b.is_game_over():break
                m=rng.choice(sorted(b.legal_moves,key=lambda t:t.uci()));trail.append(m.uci());b.push(m)
            if b.is_game_over() or b.is_check() or b.epd() in used_epd or key(b.fen()) in blocked: continue
            eng.configure({'Clear Hash':None})
            cp=eng.analyse(b,chess.engine.Limit(nodes=8192))['score'].white().score()
            if cp is None or abs(cp)>90:continue
            used_epd.add(b.epd());arena.append(dict(epd=b.epd(),line=trail,screening_white_cp=cp))
    (out/'holdout.epd').write_text('\n'.join(r['epd']for r in arena)+'\n')
    dump(out/'holdout.json',arena)
    dump(out/'preregistration.json',dict(base='6709f1e9541b524f05656895770da16ff8c1be43',pgn_sha=sha(src),data_sha=sha(out/'positions.jsonl'),arena_sha=sha(out/'holdout.epd'),panel_attempts=attempts,source='all 200 Stage 6 node-target games; split by whole opening+color pair; canonicalize STM/color+rank and horizontal reflection and exclude entire higher-priority split candidate positions',rows=dict(collections.Counter(r['split']for r in res)),roots=roots_per_split,baseline='unchanged Stage6 classical; identical 100 new openings/color swap; each tested build vs full SF19',controls='original Stage5 NN initial weights; independent Stockfish-only and full consensus fine-tunes, matching initial weights/optimizer/row order/selection, final unopened arena of 200 games per variant',match='1 thread each; 16MB; 4096 nodes/move; generous safety clock; no resignation or eval adjudication. Report all wins, draws, losses; no Elo claim',data_seed=240001,opening_seed=240002))
    print('Data and locked panel:',len(res),len(arena),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sf');p.add_argument('out',type=Path);a=p.parse_args();run(a.sf,a.out)
