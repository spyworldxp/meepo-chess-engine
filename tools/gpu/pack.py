#!/usr/bin/env python3
"""Disk-backed, priority-split deduplication and bounded sparse feature shards.
Gold generated test/validation processed first, then generated/public train.
Raw files immutable; SQLite jobs make interrupted packing resumable.
"""
import argparse,collections,json,os,sqlite3,struct,subprocess
from pathlib import Path
import chess,numpy as np
from .common import *
from .import_legacy import SOURCE as LEGACY, IDENTITY as LEGACY_ID, LABEL_SHA as LEGACY_LABELS

def key(b):return ' '.join(b.fen().split()[:4])
def board(f):
 b=chess.Board(f)
 if not b.is_valid():raise ValueError('invalid FEN')
 return b
def valid_wdl(w):
 return w is None or (isinstance(w,list)and len(w)==3 and all(isinstance(x,int)and x>=0 for x in w) and sum(w)>0)
def verify_record(r,manifest):
 source=manifest['source'];assert r['source']==source
 if source=='original-generated':
  assert r['split']==split_for(r['gid']) and r['game']==f"{manifest['fingerprint'][:20]}:{r['gid']}" and str(r['gid']) in manifest['games']
 elif source==LEGACY:
  if not (manifest['source_provenance']['label_sha256']==LEGACY_LABELS and r['game'].startswith(LEGACY_ID) and manifest['games'][r['game']]==r['split'] and r['split'] in SPLITS):
   raise ValueError('legacy source/game disposition mismatch')
 else:
  assert source=='public-lichess-cc0' and r['split']=='train' and r['group_unknown'] and r['kind']=='static' and r['source_id']==manifest['source_id'] and r.get('outcome')is None
 if r['kind']=='static':
  b=board(r['fen']);assert isinstance(r['cp'],int)and abs(r['cp'])<=2000 and valid_wdl(r.get('wdl'))and r.get('outcome')in (None,0,.5,1)
  if source=='original-generated':assert r['nodes']>=manifest['settings']['nodes']*.95
  if source==LEGACY and not (r['nodes'] is None and r.get('wdl') is None and r.get('outcome') is None and r['cp']==r['white_cp']*(1 if b.turn else -1)):
   raise ValueError('legacy static evidence mismatch')
  return key(b),[key(b)]
 assert r['kind']=='ranking'and source in ('original-generated',LEGACY)
 b=board(r['root']);keys=[key(b)];assert len(r['candidates'])>=2 and len({c['move']for c in r['candidates']})==len(r['candidates'])
 for c in r['candidates']:
  x=b.copy(stack=False);x.push_uci(c['move'])
  for m in c['pv']:x.push_uci(m)
  assert x.fen(en_passant='fen')==c['fen'] and c['sign']==(1 if x.turn==b.turn else -1)
  budget=(manifest['settings']['ranking_deep_nodes' if r['deep'] else 'ranking_nodes'] if source==LEGACY else manifest['settings']['deep_nodes'])
  assert abs(c['teacher_cp'])<=2000 and valid_wdl(c.get('teacher_wdl')) and c['nodes']>=budget*.95
  keys.append(key(x))
 return keys[0],keys

def encode(encoder,fens):
 p=subprocess.run([encoder,'gpu-features'],input=('\n'.join(fens)+'\n').encode(),capture_output=True,check=True)
 raw=memoryview(p.stdout);offset=0;ids=[];ptr=[0];mat=[];phase=[]
 for _ in fens:
  m,ph=struct.unpack_from('<iH',raw,offset);offset+=6;mat.append(m);phase.append(ph)
  for side in (0,1):
   n,=struct.unpack_from('<H',raw,offset);offset+=2
   zz=np.frombuffer(raw[offset:offset+2*n],dtype='<u2');offset+=2*n
   assert n and zz.max()<INPUT and len(np.unique(zz))==n
   ids.extend(zz.tolist());ptr.append(len(ids))
 assert offset==len(raw)
 return np.array(ids,'<u2'),np.array(ptr,'<i8'),np.array(mat,'<i4'),np.array(phase,'u1')
def encode_part(root,name,encoder,records,split):
 fens=[];cp=[];wdl=[];outcome=[];sign=[];kind=[];ro=[0]
 def add(f,t,w,o,s):
  fens.append(f);cp.append(float(t));wdl.append([v/sum(w)for v in w]if w is not None else [-1.,-1.,-1.]);outcome.append(float(o)if o is not None else np.nan);sign.append(s)
 for r in records:
  if r['kind']=='static':
   kind.append(0);add(r['fen'],r['cp'],r.get('wdl'),r.get('outcome'),1)
  else:
   kind.append(1)
   for c in r['candidates']:add(c['fen'],c['teacher_cp'],c.get('teacher_wdl'),None,c['sign'])
  ro.append(len(fens))
 ids,ptr,mat,phase=encode(encoder,fens)
 file=root/(name+'.npz');tmp=root/(name+f'.{os.getpid()}.tmp')
 with tmp.open('xb')as f:
  np.savez_compressed(f,ids=ids,offsets=ptr,material=mat,phase=phase,cp=np.array(cp,'f4'),wdl=np.array(wdl,'f4'),outcome=np.array(outcome,'f4'),sign=np.array(sign,'i1'),kind=np.array(kind,'u1'),record_offsets=np.array(ro,'<i8'))
  f.flush();os.fsync(f.fileno())
 os.replace(tmp,file)
 side=root/(name+'.jsonl');temp=root/(name+f'.{os.getpid()}.json.tmp')
 with temp.open('x',encoding='utf-8')as f:
  for r in records:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
  f.flush();os.fsync(f.fileno())
 os.replace(temp,side)
 return dict(split=split,file=file.name,sha256=digest(file),records_file=side.name,records_sha256=digest(side),records=len(records),positions=len(fens),active_ids=len(ids),bytes=file.stat().st_size,kinds=dict(collections.Counter(r['kind']for r in records)))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('encoder');p.add_argument('out');p.add_argument('--raw',nargs='+',required=True);p.add_argument('--books',nargs='+',required=True);p.add_argument('--max-records',type=int,default=1024)
 a=p.parse_args();assert a.max_records>0
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);inputs=[]
 for raw in a.raw:
  for f in sorted(Path(raw).glob('*.manifest.json')):
   m=read_json(f);assert m['schema']==SCHEMA and m['source']in ('original-generated','public-lichess-cc0',LEGACY)
   file=safe_relative(m['file'],Path(raw));assert digest(file)==m['sha256'];inputs.append((digest(f),m,file))
 # Check game assignments across raw shards before deduplication can hide a conflict.
 legacy_groups={}
 for _,m,_ in inputs:
  if m['source']==LEGACY:
   for game,split in m['games'].items():
    if split not in SPLITS or legacy_groups.setdefault(game,split)!=split:raise ValueError('cross-split legacy game')
 assert inputs and len({h for h,m,f in inputs})==len(inputs)
 assert len({m['sha256']for h,m,f in inputs})==len(inputs)
 inputs.sort(key=lambda q:(q[1]['source']=='public-lichess-cc0',q[0]))
 settings=dict(schema=ENCODED,encoder_sha256=digest(a.encoder),raw_manifest_sha256=[q[0]for q in inputs],books_sha256=[digest(p)for p in a.books],max_records=a.max_records,architecture=dict(maps=MAPS,buckets=BUCKETS,input=INPUT))
 fingerprint=hash_json(settings)
 db=sqlite3.connect(out/'state.sqlite',isolation_level=None)
 db.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT); CREATE TABLE IF NOT EXISTS seen(k TEXT PRIMARY KEY,split TEXT) WITHOUT ROWID; CREATE TABLE IF NOT EXISTS records(kind TEXT,root TEXT,PRIMARY KEY(kind,root)) WITHOUT ROWID; CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, result TEXT);")
 prior=db.execute("SELECT v FROM meta WHERE k='fingerprint'").fetchone()
 if prior and prior[0]!=fingerprint:raise RuntimeError('packing inputs/settings changed; use a new output')
 if prior is None:
  db.execute('BEGIN IMMEDIATE')
  db.execute("INSERT INTO meta VALUES('fingerprint',?)",(fingerprint,))
  for file in a.books:
   for line in Path(file).read_text().splitlines():
    if not line or line.startswith('#'):continue
    b=chess.Board()
    for move in line.split():b.push_uci(move)
    db.execute('INSERT OR IGNORE INTO seen VALUES (?,?)',(key(b),'blocked'))
  db.commit()
 for split in SPLITS:
  for tag,m,file in inputs:
   job=f'{split}-{tag}';prior=db.execute('SELECT result FROM jobs WHERE id=?',(job,)).fetchone()
   if prior:
    for s in json.loads(prior[0])['parts']:
     assert digest(out/s['file'])==s['sha256']and digest(out/s['records_file'])==s['records_sha256']
    continue
   db.execute('BEGIN IMMEDIATE');parts=[];batch=[];counts=collections.Counter()
   try:
    def flush():
     if batch:parts.append(encode_part(out,f'{split}-{tag[:20]}-{len(parts):04d}',a.encoder,batch,split));batch.clear()
    with open(file,encoding='utf-8')as f:
     for line in f:
      r=json.loads(line)
      if r['split']!=split:continue
      root,keys=verify_record(r,m);counts['seen']+=1;keys=set(keys)
      # Validation/test gold precedence; reject whole root/group on any
      # cross-split exact root or leaf match. Public never enters gold.
      conflict=any((z:=db.execute('SELECT split FROM seen WHERE k=?',(k,)).fetchone())and z[0]!=split for k in keys)
      duplicate=db.execute('SELECT 1 FROM records WHERE kind=? AND root=?',(r['kind'],root)).fetchone()
      if conflict or duplicate:counts['dropped_conflict'if conflict else 'dropped_duplicate']+=1;continue
      db.execute('INSERT INTO records VALUES(?,?)',(r['kind'],root))
      db.executemany('INSERT OR IGNORE INTO seen VALUES(?,?)',[(k,split)for k in keys]);batch.append(r);counts['accepted']+=1
      if len(batch)>=a.max_records:flush()
    assert counts['seen']==m['counts'].get(split,0),(file,split,counts,m['counts'])
    flush()
    db.execute('INSERT INTO jobs VALUES(?,?)',(job,json.dumps(dict(counts=dict(counts),parts=parts,source=m['source']))));db.commit()
    print(split,file.name,dict(counts),flush=True)
   except BaseException:db.rollback();raise
 shards=[];count=collections.Counter();sources=collections.Counter()
 for (s,)in db.execute('SELECT result FROM jobs ORDER BY id'):
  j=json.loads(s);shards.extend(j['parts']);count.update(j['counts']);sources[j['source']]+=j['counts'].get('accepted',0)
 assert all(any(x['split']==s for x in shards)for s in SPLITS),'require real generated train/validation/test records'
 manifest=dict(settings=settings,fingerprint=fingerprint,schema=ENCODED,shards=shards,counts=dict(count),accepted_sources=dict(sources),splits={s:dict(records=sum(x['records']for x in shards if x['split']==s),positions=sum(x['positions']for x in shards if x['split']==s))for s in SPLITS},blocked_benchmark_roots=db.execute("SELECT count(*)FROM seen WHERE split='blocked'").fetchone()[0],provenance=[dict(raw_manifest_sha256=h,source=m['source'],license=m['license'],settings=m.get('settings'),source_provenance=m.get('source_provenance'),teacher_name=m.get('teacher_name'),sha256=m['sha256'])for h,m,f in inputs])
 write_json_atomic(out/'dataset.json',manifest);db.close();print(json.dumps(manifest['splits']))
if __name__=='__main__':main()
