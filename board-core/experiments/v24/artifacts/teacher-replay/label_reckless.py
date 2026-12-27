"""Pinned Reckless 0.9.0 teacher. Usage: python label_reckless.py INPUT.jsonl BINARY OUTPUT_DIR."""
import collections, hashlib, json, os, pathlib, statistics, sys, time
import chess, chess.engine
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    p=out_dir/name; tmp=p.with_suffix(p.suffix+'.part'); tmp.write_text(json.dumps(obj,indent=2)+'\n'); tmp.replace(p)
manifest,exe,out_dir=map(lambda x:pathlib.Path(x).resolve(),sys.argv[1:4]); out_dir.mkdir(exist_ok=True,parents=True)
binaryhash='09ba1634faaffec55d237a7efecfb27d5152f6f1400f24dd63af9bde00a054f6'
assert sha(exe)==binaryhash
source='0e92358f5acd66e5ac77b1bf558202e47c515435'
rows=[json.loads(x) for x in manifest.read_text().splitlines() if x.strip()]
assert len(set(r['id'] for r in rows))==len(rows)
counts=collections.Counter(); depths=[]; ns=[]; bad=[]; data=[]; rec=[]; uci={}; start=time.time()
with chess.engine.SimpleEngine.popen_uci(str(exe),timeout=20) as e:
    uci=e.id; assert uci['name']=='Reckless 0.9.0'
    e.configure({'Threads':1,'Hash':16})
    for i,row in enumerate(rows):
        b=chess.Board(row['fen'])
        assert b.is_valid(),row['id']
        if b.is_game_over(): bad.append({'id':row['id'],'reason':'terminal-root'}); continue
        # Fresh game identity sends ucinewgame, preventing cross-split hash/history.
        with e.analysis(b,chess.engine.Limit(nodes=8192),game=object(),info=chess.engine.INFO_ALL) as it:
            infos=list(it); result=it.wait()
        move=result.move
        assert move is not None and move in b.legal_moves
        perfect=[r for r in infos if r.get('pv') and r['pv'][0]==move and 'score' in r and r.get('depth',0)>0 and not r.get('upperbound',False) and not r.get('lowerbound',False)]
        if not perfect: bad.append({'id':row['id'],'reason':'no unbounded score on actual final bestmove','move':move.uci()});continue
        info=max(enumerate(perfect),key=lambda ir:(ir[1]['depth'],ir[0]))[1]
        t=b.copy(stack=False)
        for mv in info['pv']:
            assert mv in t.legal_moves,(row['id'],mv,t.fen())
            t.push(mv)
        assert info['score'].turn==b.turn
        val=info['score'].pov(b.turn); cp=val.score(); mate=val.mate()
        assert (cp is None)!=(mate is None)
        nodes=max(r.get('nodes',0) for r in infos)
        assert nodes>=info['nodes']>0 and info['depth']>0
        rec.append({'id':row['id'],'pv':list(map(str,info['pv'])),'score_nodes':info['nodes'],'lowerbound_filtered':any(r.get('lowerbound') for r in infos),'upperbound_filtered':any(r.get('upperbound') for r in infos)})
        counts[row['split']]+=1; counts['mate' if val.is_mate() else 'cp']+=1
        ns.append(nodes);depths.append(info['depth'])
        data.append({'id':row['id'],'fen':row['fen'],'cp':cp,'mate':mate,'bestmove':move.uci(),'depth':info['depth'],'nodes':nodes})
        if (i+1)%256==0: print(f'{i+1}/{len(rows)}; kept={len(data)}',flush=True)
    e.ping()
for k,rs in [('reckless.jsonl',data),('reckless-audit.jsonl',rec)]:
    p=out_dir/k; tmp=p.with_suffix('.jsonl.part'); tmp.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rs)); tmp.replace(p)
def stats(a):return [min(a),statistics.median(a),max(a)] if a else []
write('reckless-provenance.json',{'teacher':'Reckless','version':'0.9.0','id':uci,'source':'https://github.com/codedeliveryservice/Reckless','source_commit':source,'source_license':'AGPL-3.0','license_url':f'https://github.com/codedeliveryservice/Reckless/blob/{source}/LICENSE','asset':'https://github.com/codedeliveryservice/Reckless/releases/download/v0.9.0/reckless-linux-avx2','binary_sha256':binaryhash,'binary_bytes':exe.stat().st_size,'default_network':'v54-5478683c.nnue (embedded official binary, named in pinned build/build.rs; no network copied or shared with Meepo)','network_source':f'https://github.com/codedeliveryservice/Reckless/blob/{source}/build/build.rs','node_budget':8192,'options':{'Threads':1,'Hash':16,'MultiPV':1,'SyzygyPath':'default empty'},'game_reset':'new game / ucinewgame for each FEN','score_policy':'deepest exact non-bound UCI score matching final bestmove, side-to-move cp or signed mate-in-moves; does not encode bound as exact','nodes_policy':'maximum reported search node count (not necessarily nodes at selected score); separate audit file records scored nodes','practical_scope':'offline executable used as local teacher only; no executable, source, or network redistributed in Meepo','python_chess_version':chess.__version__,'driver_sha256':sha(pathlib.Path(__file__)),'input_sha256':sha(manifest),'output_sha256':sha(out_dir/'reckless.jsonl'),'input_records':len(rows),'written_records':len(data),'omitted':bad,'counts':counts,'score_depth_min_median_max':stats(depths),'nodes_min_median_max':stats(ns),'total_reported_nodes':sum(ns),'bounded_info_seen_on_records':sum(r['lowerbound_filtered'] or r['upperbound_filtered'] or False for r in rec),'wall_seconds':round(time.time()-start,2)})
print(f"Accepted {len(data)}, omitted {len(bad)}; {counts}; depth={stats(depths)} nodes={stats(ns)} wall={time.time()-start:.1f}s",flush=True)
