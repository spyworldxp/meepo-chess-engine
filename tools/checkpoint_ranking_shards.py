#!/usr/bin/env python3
"""Snapshot complete shards only, replay their candidate PVs, and bind hashes."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import chess
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('shards');p.add_argument('archive');a=p.parse_args()
    folder=Path(a.shards);gen=json.loads((folder/'generation.json').read_text())
    paths=sorted(folder.glob('shard-*.json'));counts=0;ids=[];pv=0
    assert paths
    for f in paths:
        d=json.loads(f.read_text());assert d['fingerprint']==gen['fingerprint'];assert f.name==f'shard-{d["chunk"]:05d}.json'
        ids.append(d['chunk'])
        for r in d['rows']:
            b=chess.Board(r['root']);assert b.is_valid()
            for c in r['candidates']:
                z=b.copy(stack=False);z.push_uci(c['move'])
                for move in c['pv']:z.push_uci(move)
                assert z.fen(en_passant='fen')==c['leaf'];pv+=1
        counts+=len(d['rows'])
    cache=folder/'excluded.keys'
    meta=dict(chunks=ids,roots=counts,legal_pv_paths=pv,raw_unmerged=True,fingerprint=gen['fingerprint'],excluded_keys_sha256=sha(cache),generation_sha256=sha(folder/'generation.json'),files_sha256={f.name:sha(f)for f in paths})
    out=Path(a.archive)
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for f in [folder/'generation.json',cache,*paths]:z.write(f,f.name)
        z.writestr('checkpoint-summary.json',json.dumps(meta,indent=2)+'\n')
    with zipfile.ZipFile(out) as z:assert z.testzip() is None
    print(json.dumps({k:v for k,v in meta.items()if k not in ('files_sha256','chunks')}|{'chunks':len(ids),'file_sha256':sha(out),'bytes':out.stat().st_size}))
if __name__=='__main__':main()
