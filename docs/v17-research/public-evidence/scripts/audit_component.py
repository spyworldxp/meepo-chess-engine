"""Independent encoded/static/provenance audit, bounded per-shard RAM."""
import collections,gzip,hashlib,json,math,os,pathlib,re,sqlite3,sys
import chess,numpy as np
from tools.gpu import common,stream
P=pathlib.Path.cwd();EX=pathlib.Path(os.environ['MEEPO_V17_EXCLUSION_DIR'])
NEW=pathlib.Path(os.environ['MEEPO_V17_PROTECTED_FEN4'])
source=common.read_json(P/'progress.json');archive=common.read_json(P/'archive.json');assert source['complete'] and archive['download_done']
# Every actual compressed byte is bound to an official range/version and its own digest.
at=0;hashall=hashlib.sha256()
for item in archive['ranges']:
 hdr=(P/item['headers']).read_text().lower().replace("\r","")
 assert 'http/2 206' in hdr or 'http/1.1 206' in hdr
 match=re.findall(r'^content-range: bytes (\d+)-(\d+)/(\d+)',hdr,re.M)[-1]
 assert match==(str(item['start']),str(item['requested_end']),str(archive['archive_size']))
 assert re.findall(r'^etag:\s*(.*)$',hdr,re.M)[-1]==archive['etag']
 if not item['partial']:assert item['end']==item['requested_end']
 f=P/item['file'];assert item['start']==at and f.stat().st_size==item['bytes']==item['end']-item['start']+1;assert common.digest(f)==item['sha256']
 with f.open('rb')as fp:
  for block in iter(lambda:fp.read(2**20),b''):hashall.update(block)
 at=item['end']+1
assert archive['ranges'][0]['sha256']=='447ab656c87861b4103de37a53e1da63a1f4900f5da24e7b2af87adf416da020'
assert at==archive['contiguous_prefix_bytes']<=500*2**20 and hashall.hexdigest()==archive['prefix_sha256']
err=(P/'decode.log').read_text(errors='replace').strip()
if 'corrupt' in err.lower() or 'checksum' in err.lower() or 'unsupported format' in err.lower():raise ValueError(err)
if source['stop_reason']=='bounded_prefix_exhausted':assert source['archive_bytes_fed_upper_bound']==at,(source['archive_bytes_fed_upper_bound'],at)
blocked=set()
with gzip.open(EX/'blocked-fens.txt.gz','rt')as f:blocked.update(x.strip()for x in f if x.strip())
assert len(blocked)==source['blocked_unique_fens'] and common.digest(EX/'blocked-fens.txt.gz')==source['exclusion_index']
new=set(NEW.read_text().splitlines());assert len(new)==12
d=stream.Data(P/'packed');assert d.manifest['complete'] and not d.shards('validation') and not d.shards('test')
db=sqlite3.connect(P/'independent-audit.sqlite3')
db.executescript('PRAGMA journal_mode=WAL;PRAGMA synchronous=NORMAL;PRAGMA cache_size=-32768;CREATE TABLE seen (fen TEXT PRIMARY KEY) WITHOUT ROWID')
n=0;side=collections.Counter();phase=collections.Counter();joint=collections.Counter();late_protected=[];shards=0;samples=0
raw_m={m['file']:m for p in (P/'raw').glob('*.manifest.json')for m in [common.read_json(p)]}
for sh in d.shards('train'):
 ar=d.load(sh);assert sh['records']==sh['positions'];assert np.all(ar['kind']==0) and np.all(ar['sign']==1) and np.all(ar['wdl']==-1) and np.isnan(ar['outcome']).all() and np.all(np.diff(ar['record_offsets'])==1)
 name=pathlib.Path(sh['records_file']).name.removeprefix('train-');m=raw_m[name];raw=P/'raw'/m['file'];assert common.digest(raw)==m['sha256']==sh['records_sha256']
 with raw.open()as f:
  for i,line in enumerate(f):
   r=json.loads(line);assert r['split']=='train'and r['source']=='public-lichess-cc0'and r['source_id']==source['source_id']and r['group_unknown']is True and r['kind']=='static'and r['wdl']is None and r['outcome']is None and r['depth']>=20
   fields=r['fen'].split();assert len(fields)==6 and fields[4:]==['0','1'];k=' '.join(fields[:4])
   assert k not in blocked
   if k in new:late_protected.append(dict(shard=sh['file'],line=i+1,fen4=k))
   # Verify exact label orientation, original POV, synthetic unknown identity, and encoded phase.
   assert int(round(r['source_white_cp']*(1 if fields[1]=='w'else -1)))==r['cp']==int(ar['cp'][i])
   assert r['game']=='unknown:'+hashlib.sha256(k.encode()).hexdigest()[:32]
   assert r['material_phase']==int(ar['phase'][i])
   db.execute("INSERT INTO seen VALUES (?)",(k,))
   n+=1;side[fields[1]]+=1;phase[r['phase_bucket']]+=1;joint[r['phase_bucket'],fields[1]]+=1
   if n%997==0:
    b=chess.Board(r['fen']);assert b.is_valid()and not b.is_insufficient_material() and ' '.join(b.fen().split()[:4])==k and b.parse_uci(r['first_pv_move'])in b.legal_moves
    samples+=1
 assert i+1==sh['records'];db.commit();shards+=1
 if shards%32==0:print('Audited shards',shards,'rows',n,flush=True)
assert n==source['accepted']==source['encoded']==d.manifest['splits']['train']['positions']
assert dict(phase)==source['phase'] and dict(side)==source['side']
with (P/'accepted-fens.txt.gz').open('wb')as raw:
 with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0)as out:
  for k, in db.execute('SELECT fen FROM seen ORDER BY fen'):out.write((k+'\n').encode())
db.close()
# Largest possible exact 30/40/30 with equal side and no row duplication.
# one bundle is 3 early W+3 early B+4 middle W+4 middle B+3 late W+3 late B = 20.
weights={'early':3,'middle':4,'late':3}
groups=min(joint[p,s]//w for p,w in weights.items()for s in ('w','b'))
res=dict(accepted=n,encoded=n,public_train_only=True,phase=dict(phase),side=dict(side),phase_side={p:{s:joint[p,s]for s in ('w','b')}for p in weights},paired_exact_phase_balanced_possible=groups*20,largest_exact_phase_target={p:{s:groups*w for s in ('w','b')}for p,w in weights.items()},unique_against_prior=len(blocked),duplicate_rows=0,prior_overlap=0,v17_late_reserved_roots_sha256=common.digest(NEW),v17_late_reserved_overlaps=late_protected,
 manifest_sha256=common.digest(P/'packed/dataset.json'),accepted_fen4_sha256=common.digest(P/'accepted-fens.txt.gz'),archive_final_prefix_sha256=archive['prefix_sha256'],archive_final_prefix_bytes=at,
 archive_source_http_etag=archive['etag'],archive_actual_last_modified=archive['last_modified_http'],decoded_rows=source['decoded_rows'],decoded_sha256=source['decoded_sha256'],decoded_compressed_fed_upper_bound=source['archive_bytes_fed_upper_bound'],decoder_diagnostics=err,
 shards=shards,position_samples_replayed=samples,white_pov_order=source['multipv_white_pov_order'],source_scan_rejections=source['counts'])
common.write_json_atomic(P/'independent-audit.json',res)
print(json.dumps({k:v for k,v in res.items()if k not in ('source_scan_rejections','decoder_diagnostics')},indent=2))
