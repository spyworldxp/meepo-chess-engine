"""Stream bounded CC0 evaluated FENs; canonical exact exclusion, phase/side quota,
white-to-side-to-move conversion, raw manifests and V15 sparse packed component.
All public positions train-only; unknown game identity stays explicit.
"""
import argparse,collections,gzip,hashlib,json,math,os,pathlib,signal,sqlite3,subprocess,threading,time
import chess
from tools.gpu import common,pack
P=pathlib.Path.cwd()
SRC='public-lichess-cc0';TARGET=1_000_000
GOAL={'early':150000,'middle':200000,'late':150000}
EX=pathlib.Path(os.environ['MEEPO_V17_EXCLUSION_DIR'])
ENC=pathlib.Path(os.environ['MEEPO_ENCODER'])
PREV=pathlib.Path(os.environ['MEEPO_V15_POV_AUDIT'])
SEED_SOURCE=dict(source=SRC,license='CC0-1.0',url='https://database.lichess.org/#evals',download='https://database.lichess.org/lichess_db_eval.jsonl.zst',
 http_etag='"6b0fc34a-54046f32a"',http_last_modified='Wed, 02 Dec 2026 07:05:46 GMT',
 public_web_page_advertised_date='2026-12-24',min_depth=20,cp_max_abs=2000,cp_perspective='white_to_stm',evaluation_choice='deepest then highest knodes, first PV only',
 training_only=True,game_identity='unknown position-only corpus; game key is synthetic canonical position digest, not a game ID',
 phase_definition='N/B=1,R=2,Q=4 both sides; capped at 24; early 19-24, middle 9-18, late 0-8',
 tactical_definition='chosen first legal PV move is capture/promotion/check/evasion, otherwise quiet',
 goal_each_side=GOAL,tactical_bounds={'max_tactical':0.55,'max_quiet':0.80},prior_pov_audit_sha256=common.digest(PREV),
 exclusions_sha256=common.digest(EX/'blocked-fens.txt.gz'),exclusion_audit_sha256=common.digest(EX/'exclusion-audit.json'))
SID=common.hash_json(SEED_SOURCE)
RAW=P/'raw';PACK=P/'packed';BATCH=4096
RAW.mkdir(exist_ok=False);PACK.mkdir(exist_ok=False)
DB=sqlite3.connect(P/'dedup.sqlite3')
DB.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA cache_size=-32768; CREATE TABLE seen (fen TEXT PRIMARY KEY,k INTEGER NOT NULL) WITHOUT ROWID")
with gzip.open(EX/'blocked-fens.txt.gz','rt')as f:DB.executemany("INSERT INTO seen VALUES (?,0)",((x.strip(),)for x in f if x.strip()))
DB.commit()
blocked=DB.execute('SELECT count(*) FROM seen').fetchone()[0]
assert blocked==json.loads((EX/'exclusion-audit.json').read_text())['blocked_fens']
print('Blocked canonical FEN4 keys',blocked,'source ID',SID,flush=True)
started=time.monotonic()
counts=collections.Counter();caps=collections.Counter();tactical_counts=collections.Counter();depth=collections.Counter();men=collections.Counter();povs=collections.Counter()
rawparts=[];parts=[];batch=[];accepted=0;last_report=started;decoded=hashlib.sha256()
stop=threading.Event();feedstate={'bytes':0,'error':None,'complete_range_files':0}
stop_reason=None
def feed(proc):
 next_offset=0
 try:
  while not stop.is_set():
   if not (P/'archive.json').exists():time.sleep(1);continue
   j=json.loads((P/'archive.json').read_text())
   nxt=next((x for x in j['ranges']if x['start']==next_offset),None)
   if nxt:
    f=P/nxt['file'];assert f.stat().st_size==nxt['bytes'] and common.digest(f)==nxt['sha256']
    if not nxt['partial']:feedstate['complete_range_files']+=1
    with f.open('rb')as s:
     for b in iter(lambda:s.read(2**20),b''):
      if stop.is_set():break
      proc.stdin.write(b);feedstate['bytes']+=len(b)
    next_offset=nxt['end']+1
   elif j['download_done']:break
   else:time.sleep(1)
 except (BrokenPipeError,ValueError):pass
 except BaseException as e:feedstate['error']=repr(e)
 finally:
  try:proc.stdin.close()
  except (BrokenPipeError,OSError):pass
def report(final=False):
 current=json.loads((P/'archive.json').read_text())
 return dict(source_id=SID,source=SEED_SOURCE,elapsed_seconds=round(time.monotonic()-started,2),
  decoded_rows=counts['decoded'],decoded_sha256=decoded.hexdigest(),counts=dict(counts),accepted=accepted,encoded=sum(x['positions']for x in parts),
  phase_side={p:{s:caps[p,s]for s in ('w','b')}for p in GOAL},
  phase_side_tactics={p:{s:{t:tactical_counts[p,s,t]for t in ('quiet','tactical')}for s in ('w','b')}for p in GOAL},
  phase={p:sum(caps[p,s]for s in ('w','b'))for p in GOAL},
  side={s:sum(caps[p,s]for p in GOAL)for s in ('w','b')},
  material_piece_count=dict(men),depth=dict(depth),multipv_white_pov_order=dict(povs),
  blocked_unique_fens=blocked,training_only=True,unknown_game_groups=True,
  exclusion_index=SEED_SOURCE['exclusions_sha256'],archive_prefix_available_bytes=current['contiguous_prefix_bytes'],archive_prefix_sha256=current['prefix_sha256'],
  archive_bytes_fed_upper_bound=feedstate['bytes'],feed_error=feedstate['error'],
  stop_reason=stop_reason,complete=final,shards=len(parts),encoder_sha256=encoder_hash)
def save_progress(final=False):
 r=report(final)
 common.write_json_atomic(P/'progress.json',r)
 manifest=dict(schema=common.ENCODED,settings=dict(architecture=dict(maps=common.MAPS,buckets=common.BUCKETS,input=common.INPUT),encoder_sha256=encoder_hash),
   component='v17-public-train-only',complete=final,source_provenance=SEED_SOURCE,counts=dict(counts),shards=parts,
   accepted_sources={SRC:accepted},splits={s:dict(records=accepted if s=='train'else 0,positions=accepted if s=='train'else 0)for s in common.SPLITS},
   phase_side=r['phase_side'],phase_side_tactics=r['phase_side_tactics'],source_report=r)
 common.write_json_atomic(PACK/'dataset.json',manifest)
 print('Scanned',counts['decoded'],'accepted',accepted,'encoded',r['encoded'],'phase',r['phase'],'side',r['side'],'received MiB',round(r['archive_prefix_available_bytes']/2**20,1),'elapsed s',r['elapsed_seconds'],flush=True)
def flush():
 if not batch:return
 name=f'public-v17-{len(rawparts):07d}'
 f=RAW/(name+'.jsonl');tmp=f.with_suffix('.tmp')
 with tmp.open('x')as o:
  for r in batch:o.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
 tmp.replace(f)
 m=dict(schema=common.SCHEMA,source=SRC,license='CC0-1.0',source_provenance=SEED_SOURCE,source_id=SID,file=f.name,sha256=common.digest(f),bytes=f.stat().st_size,counts=dict(train=len(batch),validation=0,test=0),kinds=dict(static=len(batch),ranking=0))
 common.write_json_atomic(f.with_suffix('.manifest.json'),m)
 for r in batch:pack.verify_record(r,m)
 out=pack.encode_part(PACK,'train-'+name,str(ENC),batch,'train')
 assert out['positions']==out['records']==len(batch) and out['records_sha256']==m['sha256']
 parts.append(out);rawparts.append(m);DB.commit();batch.clear()
 save_progress()
def phase_of(placement):
 # Lower-case material phase, no board allocation if bucket full.
 m=placement.lower()
 v=min(24,m.count('n')+m.count('b')+2*m.count('r')+4*m.count('q'))
 return ('early'if v>=19 else'middle'if v>=9 else'late'),v
def orient_check(e,bturn):
 p=e['pvs']
 if len(p)<2:return
 for x,y in zip(p,p[1:]):
  if not isinstance(x,dict)or not isinstance(y,dict):continue
  a=x.get('cp');z=y.get('cp')
  if type(a)not in (int,float)or type(z)not in (int,float)or a==z or not(math.isfinite(a)and math.isfinite(z)):continue
  side='white'if bturn else'black'
  correct=(a>z)if bturn else(a<z)
  povs[side+('_consistent'if correct else'_inconsistent')]+=1
def parse(line,index):
 try:row=json.loads(line);fields=row['fen'].split()
 except (ValueError,KeyError,TypeError,AttributeError):counts['malformed']+=1;return
 if len(fields)==4:fields+=['0','1']
 if len(fields)!=6 or fields[1]not in ('w','b'):counts['malformed_fen']+=1;return
 side=fields[1];ph,phase=phase_of(fields[0])
 # Regardless of previous selected balance, validate source scores' orientation on multi-PV studies (not training extra rows).
 try:
  evals=[x for x in row.get('evals',[])if isinstance(x,dict)and type(x.get('depth'))is int and x['depth']>=20 and isinstance(x.get('knodes'),(int,float))and math.isfinite(x['knodes'])and x['knodes']>=0 and isinstance(x.get('pvs'),list)and x['pvs']]
  if not evals:counts['depth_or_nodes']+=1;return
  ev=max(evals,key=lambda x:(x['depth'],x['knodes']));pv=ev['pvs'][0];cp=pv.get('cp')
  # WHITE-POV ordering audit all eligible multi-PV evaluations, not only chosen single-PV.
  for e in evals:orient_check(e,side=='w')
  if type(cp)not in (int,float)or not math.isfinite(cp)or abs(cp)>2000:counts['mate_or_cp_bounds']+=1;return
  if caps[ph,side]>=GOAL[ph]:counts['phase_side_cap']+=1;return
  # Most canonical keys already have no ep field; normalize EP using a legal board.
  if fields[3]=='-':
   k=' '.join(fields[:4]);prior=DB.execute('SELECT k FROM seen WHERE fen=?',(k,)).fetchone()
   if prior:counts['excluded_prior'if prior[0]==0 else'duplicate_selected']+=1;return
  b=chess.Board(' '.join(fields))
  if not b.is_valid()or b.is_insufficient_material():counts['invalid_or_terminal']+=1;return
  move=b.parse_uci(pv['line'].split()[0]);assert b.is_legal(move)
  k=' '.join(b.fen(en_passant='legal').split()[:4])
  prior=DB.execute('SELECT k FROM seen WHERE fen=?',(k,)).fetchone()
  if prior:counts['excluded_prior'if prior[0]==0 else'duplicate_selected']+=1;return
  tactic='tactical' if b.is_check()or b.is_capture(move)or move.promotion or b.gives_check(move)else'quiet'
  maxcap=int(GOAL[ph]*(.55 if tactic=='tactical'else .80))
  if tactical_counts[ph,side,tactic]>=maxcap:counts['tactic_cap']+=1;return
  cp_stm=int(round(cp if b.turn else -cp))
  r=dict(kind='static',source=SRC,source_id=SID,game='unknown:'+hashlib.sha256(k.encode()).hexdigest()[:32],group_unknown=True,split='train',
   fen=k+' 0 1',cp=cp_stm,wdl=None,depth=ev['depth'],nodes=int(ev['knodes']*1000),outcome=None,
   source_line=index,source_white_cp=cp,first_pv_move=move.uci(),phase_bucket=ph,material_phase=phase,tactical_bucket=tactic)
 except (ValueError,KeyError,TypeError,OverflowError,IndexError,AttributeError,AssertionError):
  counts['invalid_fen_or_pv']+=1;return
 DB.execute("INSERT INTO seen VALUES (?,1)",(k,));caps[ph,side]+=1;tactical_counts[ph,side,tactic]+=1;depth[str(ev['depth'])]+=1;pieces=len(b.piece_map());men['2-7'if pieces<=7 else'8-16'if pieces<=16 else'17-24'if pieces<=24 else'25-32']+=1
 return r
encoder_hash=common.digest(ENC)
proc=subprocess.Popen(['zstd','-q','-dc'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(P/'decode.log').open('wb'))
thread=threading.Thread(target=feed,args=(proc,),daemon=True);thread.start()
def stop_after(*args):
 global stop_reason
 stop_reason='operator_stop_or_time_cap';(P/'stop-acquisition').touch()
 # Let downloader finish current bounded connections so source file provenance remains exact.
signal.signal(signal.SIGTERM,stop_after);signal.signal(signal.SIGINT,stop_after)
try:
 for line in proc.stdout:
  if not line.endswith(b'\n'):
   counts['trailing_incomplete_line']+=1;break
  counts['decoded']+=1;decoded.update(line)
  r=parse(line,counts['decoded'])
  if r:
   batch.append(r);accepted+=1;counts['accepted']+=1
  if len(batch)>=BATCH:flush()
  if accepted>=TARGET:stop_reason='quota_target_met';(P/'stop-acquisition').touch();break
  if (P/'stop-acquisition').exists() or time.monotonic()-started>1500:
   stop_reason=stop_reason or 'time_or_operator_cap';(P/'stop-acquisition').touch();break
 if not stop_reason:stop_reason='bounded_prefix_exhausted'
 flush()
finally:
 stop.set();proc.stdout.close();proc.terminate() if proc.poll() is None else None;thread.join(timeout=15)
 try:proc.wait(timeout=15)
 except subprocess.TimeoutExpired:proc.kill();proc.wait()
 DB.commit();DB.close()
assert feedstate['error'] is None,feedstate
# Exclude accidental POV conversion inversion by checking both side ordering on original multipv (no teacher compute).
for s in ('white','black'):
 a=povs[s+'_consistent'];b=povs[s+'_inconsistent'];assert a>=100 and a/(a+b)>.98,(s,a,b)
assert sum(x['positions']for x in parts)==accepted
save_progress(True)
