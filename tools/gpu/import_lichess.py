#!/usr/bin/env python3
"""Bounded CC0 Lichess position-evaluation import (train-only, no game IDs).
No network downloads. Accept local JSONL/.zst/.gz or decoded stdin.
"""
import argparse,gzip,hashlib,io,json,math,sys
from pathlib import Path
import chess
from .common import SCHEMA,hash_json,digest,write_json_atomic

def reader(path):
 if path=='-':return sys.stdin,lambda:None
 p=Path(path)
 if p.suffix=='.gz':f=gzip.open(p,'rt',encoding='utf-8');return f,f.close
 if p.suffix=='.zst':
  try:import zstandard as zstd
  except ImportError as e:raise SystemExit('Install zstandard or pipe decoded JSONL: zstd -dc file.zst | python -m tools.gpu.import_lichess - ...')from e
  raw=p.open('rb');stream=zstd.ZstdDecompressor().stream_reader(raw);f=io.TextIOWrapper(stream,encoding='utf-8');return f,f.close
 f=p.open(encoding='utf-8');return f,f.close
def convert(row,min_depth,pov,source_id):
 fen=row.get('fen','').split()
 if len(fen)==4:fen+=['0','1']
 if len(fen)!=6:return None
 try:b=chess.Board(' '.join(fen))
 except ValueError:return None
 if not b.is_valid()or b.is_game_over(claim_draw=True):return None
 opts=[r for r in row.get('evals',[])if isinstance(r,dict)and isinstance(r.get('depth'),int)and r['depth']>=min_depth and r.get('pvs')]
 if not opts:return None
 best=max(opts,key=lambda r:(r['depth'],r.get('knodes',0)));pv=best['pvs'][0];cp=pv.get('cp')
 if not isinstance(cp,(float,int))or not math.isfinite(cp)or abs(cp)>2000:return None
 # The dump documentation does not explicitly specify eval JSON CP POV;
 # require operator choice and record it rather than silently guessing.
 if pov=='white'and not b.turn:cp=-cp
 key=' '.join(b.fen().split()[:4])
 return dict(kind='static',source='public-lichess-cc0',source_id=source_id,game='unknown:'+hashlib.sha256(key.encode()).hexdigest()[:32],group_unknown=True,split='train',fen=b.fen(en_passant='fen'),cp=int(round(cp)),wdl=None,depth=best['depth'],nodes=int(best.get('knodes',0)*1000),outcome=None)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('input');p.add_argument('out');p.add_argument('--snapshot',required=True,help='identifies actual export date/version')
 p.add_argument('--cp-perspective',choices=['white','stm'],required=True);p.add_argument('--limit',type=int,required=True,help='maximum accepted records (explicit bound)');p.add_argument('--scan-limit',type=int,required=True,help='maximum consumed decoded lines')
 p.add_argument('--shard-size',type=int,default=4096);p.add_argument('--min-depth',type=int,default=20);p.add_argument('--declared-source-sha256',default=None)
 a=p.parse_args();assert 0<a.limit<=a.scan_limit and a.shard_size>0
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 source=dict(source='public-lichess-cc0',url='https://database.lichess.org/',download='https://database.lichess.org/lichess_db_eval.jsonl.zst',license='CC0-1.0',snapshot=a.snapshot,cp_perspective=a.cp_perspective,declared_source_sha256=a.declared_source_sha256,minimum_depth=a.min_depth,declared_hash_is_not_verified=True,training_only=True,group_identity='unknown position corpus')
 sid=hash_json(source);stream,close=reader(a.input);consumed=hashlib.sha256();seen=accepted=0;batch=[];parts=[]
 def flush():
  if not batch:return
  data=out/f'public-{len(parts):07d}.jsonl'
  if data.exists():raise FileExistsError(data)
  tmp=data.with_suffix('.tmp')
  with tmp.open('x',encoding='utf-8')as f:
   for r in batch:f.write(json.dumps(r,separators=(',',':'))+'\n')
  tmp.replace(data)
  j=dict(schema=SCHEMA,source='public-lichess-cc0',license='CC0-1.0',source_provenance=source,source_id=sid,file=data.name,sha256=digest(data),bytes=data.stat().st_size,counts=dict(train=len(batch),validation=0,test=0),kinds=dict(static=len(batch),ranking=0))
  write_json_atomic(data.with_suffix('.manifest.json'),j);parts.append(j);batch.clear()
 try:
  for line in stream:
   if seen>=a.scan_limit or accepted>=a.limit:break
   seen+=1;consumed.update(line.encode('utf-8'))
   try:r=convert(json.loads(line),a.min_depth,a.cp_perspective,sid)
   except (ValueError,TypeError,KeyError,OverflowError):r=None
   if r is None:continue
   batch.append(r);accepted+=1
   if len(batch)>=a.shard_size:flush()
  flush()
 finally:close()
 write_json_atomic(out/'public-source.json',dict(source|dict(source_id=sid,consumed_decoded_lines=seen,consumed_decoded_sha256=consumed.hexdigest(),accepted=accepted,shards=len(parts),limit=a.limit,scan_limit=a.scan_limit)))
 print(f'Imported {accepted} train-only public positions from {seen} bounded decoded lines')
if __name__=='__main__':main()
