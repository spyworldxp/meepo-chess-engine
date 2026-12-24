#!/usr/bin/env python3
"""Audit every original generated PV and prevent cross-split position leakage."""
import argparse, collections, hashlib, json
from pathlib import Path
import chess

def key(f):return ' '.join(chess.Board(f).fen().split()[:4])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('shards');p.add_argument('out');p.add_argument('--expected-chunks',type=int,required=True);p.add_argument('--holdout-openings',nargs='*',default=[]);a=p.parse_args()
    folder=Path(a.shards);meta=json.loads((folder/'generation.json').read_text())
    rows=[]
    for n in range(a.expected_chunks):
        q=json.loads((folder/f'shard-{n:05d}.json').read_text());assert q['chunk']==n and q['fingerprint']==meta['fingerprint']
        for r in q['rows']:
            gid=r['game'];assert r['split']==('test' if gid%10==0 else 'validation' if gid%10==1 else 'train')
            assert gid in range(meta['settings']['game_offset']+n*q['games'],meta['settings']['game_offset']+(n+1)*q['games'])
            b=chess.Board(r['root']);assert b.is_valid() and len(r['candidates'])>=2
            assert len({c['move']for c in r['candidates']})==len(r['candidates'])
            for c in r['candidates']:
                z=b.copy(stack=False);z.push_uci(c['move'])
                for mv in c['pv']:z.push_uci(mv)
                assert z.fen(en_passant='fen')==c['leaf'] and c['leaf_root_sign']==(1 if z.turn==b.turn else -1)
                assert c['teacher_nodes']>=meta['settings']['nodes']*.99
                assert c['deep_nodes']==0 if not r['deep'] else c['deep_nodes']>=meta['settings']['deep_nodes']*.99
            assert r['baseline_choice'] in {c['move'] for c in r['candidates']}
            rows.append(r)
    retained=[];occupied=set();dropped=collections.Counter();counts={}
    # The benchmark books were frozen before any fresh fit. Exclude exact
    # benchmark root positions from all training/dev/test leaves and roots.
    for path in a.holdout_openings:
        for line in Path(path).read_text().splitlines():
            if not line or line.startswith('#'):continue
            b=chess.Board()
            for mv in line.split():b.push_uci(mv)
            occupied.add(key(b.fen()))
    benchmark_roots=len(occupied)
    # Give the predeclared test games priority; drop conflicting lower-priority
    # complete roots, including their associated leaf positions.
    for split in ('test','validation','train'):
        root_keys=set();current=set()
        for r in sorted((v for v in rows if v['split']==split),key=lambda q:(q['game'],q['root'])):
            k=key(r['root']);positions={k,*[key(c['leaf'])for c in r['candidates']]}
            if k in root_keys or positions&occupied:
                dropped[split]+=1;continue
            root_keys.add(k);current.update(positions);retained.append(r)
        occupied.update(current)
        group=[r for r in retained if r['split']==split]
        counts[split]=dict(roots=len(group),games=len({r['game']for r in group}),candidates=sum(len(r['candidates'])for r in group),deep=sum(r['deep']for r in group),tactical=sum(r['tactical']for r in group),sources=dict(collections.Counter(r['source']for r in group)))
    assert all(counts[x]['roots']>0 for x in counts)
    path=Path(a.out);path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n'for r in retained))
    manifest=meta|dict(chunks=a.expected_chunks,generated_roots=len(rows),retained_roots=len(retained),splits=counts,dropped=dict(dropped),candidate_paths_replayed=sum(len(r['candidates'])for r in rows),root_or_leaf_overlap_across_splits=0,excluded_benchmark_roots=benchmark_roots,benchmark_opening_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()for p in a.holdout_openings},data_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
