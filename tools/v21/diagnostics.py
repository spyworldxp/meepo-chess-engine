"""Frozen-root UCI move quality + offline ablations; no games, never self-play."""
import argparse, hashlib, json, re, statistics as st, subprocess, time
from pathlib import Path
from contextlib import ExitStack
import chess, chess.engine

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def uci(stack,p,teacher=False):
    engine=stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(Path(p).resolve())))
    engine.configure({"Hash":16,**({"Threads":1,"Skill Level":20,"UCI_LimitStrength":False} if teacher else {})})
    return engine

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('roots',type=Path);a.add_argument('out',type=Path)
    for n in ['stable','qhash','exchange','combined','sf']: a.add_argument(n)
    p=a.parse_args(); names=['stable','qhash','exchange','combined']; bins={k:getattr(p,k) for k in names}
    doc={'roots_sha256':sha(p.roots),'bins':{k:sha(v) for k,v in {**bins,'sf':p.sf}.items()},
         'roots':[], 'fixed_depth':{k:[] for k in bins}}
    for i in range(5):
        for k in names[i%4:]+names[:i%4]:
            t=subprocess.run([bins[k],'bench','11'],text=True,capture_output=True,check=True)
            nodes,seconds=re.search(r'bench nodes (\d+) elapsed ([.\d]+)s',t.stdout).groups()
            doc['fixed_depth'][k].append({'nodes':int(nodes),'s':float(seconds)})
    with ExitStack() as stack:
        eng={k:uci(stack,bins[k]) for k in names}; sf=uci(stack,p.sf,True)
        for idx,r in enumerate(json.loads(p.roots.read_text())):
            b=chess.Board(r['fen']); e={'fen':r['fen'],'phase':r['phase'],'actual':r['actual'],'versions':{}}
            for k in names:
                info=eng[k].analyse(b,chess.engine.Limit(nodes=16000),game=object())
                e['versions'][k]={'move':info['pv'][0].uci(),'depth':info['depth'],'cp':info['score'].relative.score(mate_score=32000)}
            info=sf.analyse(b,chess.engine.Limit(nodes=16000),game=object());e['sf16k_depth']=info['depth']
            info=sf.analyse(b,chess.engine.Limit(nodes=128000),game=object());top=info['pv'][0].uci();e['sf128k_free_move']=top
            # Evaluate each different move separately at identical child budget. A
            # teacher may score an alternative above its free-root favourite.
            # Only differences among these rescored alternatives are comparable.
            scores={}
            for move in sorted({top,r['actual']}|{x['move'] for x in e['versions'].values()}):
                child=b.copy();child.push_uci(move)
                term=child.outcome(claim_draw=True)
                if term:
                    cp=0 if term.winner is None else 1000 if term.winner==b.turn else -1000
                else:
                    ev=sf.analyse(child,chess.engine.Limit(nodes=128000),game=object())
                    cp=ev['score'].pov(b.turn).score(mate_score=32000)
                scores[move]=cp
            e['child_scores_root_pov_cp']=scores
            capped={k:max(-1000,min(1000,c)) for k,c in scores.items()}
            for v in e['versions'].values(): v['regret_vs_best_observed_cp']=max(capped.values())-capped[v['move']]
            doc['roots'].append(e)
            print(f"{idx+1}/24",flush=True)
    doc['summary']={k:{
        'median_depth_16k':st.median([r['versions'][k]['depth'] for r in doc['roots']]),
        'mean_regret_cp':st.mean([r['versions'][k]['regret_vs_best_observed_cp'] for r in doc['roots']]),
        'median_bench_s':st.median([i['s'] for i in doc['fixed_depth'][k]]),
        'bench_nodes':doc['fixed_depth'][k][0]['nodes'],
        'same_as_stable_moves':sum(r['versions'][k]['move']==r['versions']['stable']['move'] for r in doc['roots']),
        'same_as_deeper_sf_move':sum(r['versions'][k]['move']==r['sf128k_free_move'] for r in doc['roots'])} for k in names}
    doc['sf_median_depth_16k']=st.median(r['sf16k_depth'] for r in doc['roots'])
    doc['description']='24 distinct former V20 training openings (8/phase); preselected quiet actual Meepo moves with original teacher |score|<=400cp. Choose by SHA256("v21-quiet-20261227 "+FEN), skip repeated opening IDs across phases. 16k decision for each; every unique alternative plus 128k teacher choice and original played move is rescored from a fresh child for 128k nodes. Regret versus best among these moves, clipped to +/-1000cp before differencing. Not true best play, not independent match evidence.'
    p.out.write_text(json.dumps(doc,indent=2)+'\n');print(doc['summary'])
if __name__=='__main__': main()
