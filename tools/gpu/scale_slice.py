"""Train-only CC0 slice and old training-only replay assembly for the bounded scale pilot."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import chess
from .common import ENCODED, SCHEMA, SPLITS, digest, read_json, safe_relative, write_json_atomic
from .filter_warm_cohort import canonical, positions


def read_shard(root, shard):
    f = safe_relative(shard['records_file'], root)
    if digest(f) != shard['records_sha256']:
        raise ValueError('sidecar digest mismatch')
    with f.open() as rows:
        for line in rows:
            yield json.loads(line)


def book_keys(books):
    blocked = set()
    for p in books:
        for line in p.read_text().splitlines():
            if not line.strip() or line.startswith('#'):
                continue
            b = chess.Board()
            for move in line.split(): b.push_uci(move)
            blocked.add(canonical(b.fen()))
    return blocked


def filter_public(src, out, old, gold_raw, books, limit):
    if out.exists(): raise ValueError('use new output')
    blocked = book_keys(books)
    for root in old:
        for s in read_json(root/'dataset.json')['shards']:
            for r in read_shard(root,s):
                blocked.update(positions(r))
    for mf in sorted(gold_raw.glob('*.manifest.json')):
        m=read_json(mf); f=safe_relative(m['file'],gold_raw)
        if digest(f)!=m['sha256']:raise ValueError('bad gold raw')
        with f.open()as inp:
            for line in inp:blocked.update(positions(json.loads(line)))
    protected=len(blocked)
    src_report=read_json(src/'public-source.json')
    out.mkdir()
    kept=seen=collision=duplicate=0
    public=set();turn=Counter();phase=Counter();depth=Counter()
    for mf in sorted(src.glob('*.manifest.json')):
        if kept>=limit:break
        m=read_json(mf); f=safe_relative(m['file'],src)
        if m['source']!='public-lichess-cc0' or m['source_id']!=src_report['source_id'] or f.name!=m['file'] or digest(f)!=m['sha256']:
            raise ValueError('unexpected public source')
        rows=[]
        with f.open() as inp:
            for line in inp:
                if kept>=limit:break
                seen+=1; r=json.loads(line)
                if r['split']!='train' or r['kind']!='static' or r['group_unknown'] is not True or r['source_id']!=m['source_id']:
                    raise ValueError('public groups must remain unknown and train-only')
                k=canonical(r['fen'])
                if k in blocked:collision+=1;continue
                if k in public:duplicate+=1;continue
                public.add(k);kept+=1;rows.append(line)
                fields=r['fen'].split();turn[fields[1]]+=1
                men=sum(1 for c in fields[0] if c.isalpha())
                phase['2-7' if men<=7 else '8-16' if men<=16 else '17-24' if men<=24 else '25-32']+=1
                depth[str(r['depth'])]+=1
        if not rows:continue
        dst=out/f.name;dst.write_text(''.join(rows))
        prev=m['sha256'];m.update(sha256=digest(dst),bytes=dst.stat().st_size,counts=dict(train=len(rows),validation=0,test=0),kinds=dict(static=len(rows)),before_filter_sha256=prev)
        write_json_atomic(out/mf.name,m)
    if kept!=limit:raise ValueError(f'only {kept} disjoint rows; requested {limit}')
    report=dict(accepted=kept,scanned=seen,protected_unique_keys=protected,dropped_protected=collision,
                dropped_duplicate=duplicate,turn=dict(turn),piece_count=dict(phase),depth=dict(depth),
                source=src_report,prior_manifests=[digest(p/'dataset.json') for p in old],
                books=[digest(p) for p in books])
    write_json_atomic(out/'slice-audit.json',report)
    return report


def assemble(new, replay, out, books):
    if out.exists():raise ValueError('use new output')
    out.mkdir(); entries=[];seensplit={};games={};blocked=book_keys(books);parts={}
    for index,root in enumerate([new]+replay):
        current=read_json(root/'dataset.json');lengths=Counter()
        if current['schema']!=ENCODED:raise ValueError('wrong data format')
        for s in current['shards']:
            split=s['split']
            if index and split!='train':continue
            for r in read_shard(root,s):
                if r['split']!=split or (r['source']=='public-lichess-cc0' and (split!='train' or not r['group_unknown'])):
                    raise ValueError('split mismatch')
                if games.setdefault(r['game'],split)!=split:raise ValueError('game crosses split')
                for k in positions(r):
                    if k in blocked or seensplit.setdefault(k,split)!=split:raise ValueError('split leakage or benchmark collision')
            item=dict(s)
            for key,sha_key in [('file','sha256'),('records_file','records_sha256')]:
                f=safe_relative(s[key],root); name=f'corpus{index}-'+f.name;dst=out/name
                if digest(f)!=s[sha_key]:raise ValueError('encoded/shard digest mismatch')
                try:os.link(f,dst)
                except OSError:shutil.copyfile(f,dst)
                item[key]=name
            entries.append(item);lengths[split]+=s['positions']
        parts[str(index)]=dict(source_manifest_sha256=digest(root/'dataset.json'),train_only_replay=bool(index),positions=dict(lengths))
    manifest=dict(schema=ENCODED,shards=entries,source_parts=parts,
        splits={s:dict(records=sum(x['records']for x in entries if x['split']==s),positions=sum(x['positions']for x in entries if x['split']==s))for s in SPLITS},
        cross_split_exact_fen_overlap=0,whole_game_overlap=0,blocked_benchmark_roots=len(blocked),
        settings=dict(architecture=current['settings']['architecture'],books_sha256=[digest(p)for p in books]))
    write_json_atomic(out/'dataset.json',manifest)
    return manifest['splits']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='cmd',required=True)
    f=subs.add_parser('filter')
    for n in ['src','out','gold_raw']:f.add_argument(n,type=Path)
    f.add_argument('--old',type=Path,nargs='+',required=True);f.add_argument('--limit',type=int,required=True)
    f.add_argument('--books',type=Path,nargs='+',required=True)
    m=subs.add_parser('assemble');m.add_argument('new',type=Path);m.add_argument('out',type=Path)
    m.add_argument('--replay',type=Path,nargs='+',required=True);m.add_argument('--books',type=Path,nargs='+',required=True)
    a=p.parse_args()
    if a.cmd=='filter':
        result=filter_public(a.src,a.out,a.old,a.gold_raw,a.books,a.limit)
        print({k:v for k,v in result.items()if k not in ['source','depth']})
    else:print(assemble(a.new,a.replay,a.out,a.books))
