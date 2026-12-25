"""Bounded component merge: no train/holdout collision and immutable shard links.

Priority previous real heldout, new deep rank, prior replay, then public static.
No test labels used to select model: FEN/split audits and hashes only.
"""
import argparse,collections,gzip,json,os,pathlib,shutil,sqlite3
import chess
from .common import digest,read_json,write_json_atomic,safe_relative,ENCODED,SPLITS
from .pack import encode_part

def key(f):
 z=f.split();assert len(z)==6,f
 return ' '.join(z[:4]) if z[3]=='-' else ' '.join(chess.Board(f).fen(en_passant='legal').split()[:4])

def keys_for(r):
 if r['kind']=='static':return key(r['fen']),{key(r['fen'])},1
 assert r['kind']=='ranking' and len(r['candidates'])>=2
 root=key(r['root']);keys={root}
 b=chess.Board(r['root']);assert b.is_valid()
 for c in r['candidates']:
  child=b.copy(stack=False)
  child.push_uci(c['move']);keys.add(key(child.fen(en_passant='legal')))
  for m in c['pv']:child.push_uci(m);keys.add(key(child.fen(en_passant='legal')))
  assert child.fen(en_passant='fen')==c['fen'] and c['sign']==(1 if child.turn==b.turn else -1)
 return root,keys,len(r['candidates'])
def phase(r):
 if r.get('phase_group'):return r['phase_group']
 p=(r['fen'] if r['kind']=='static'else r['root']).split()[0].upper()
 n=min(24,p.count('N')+p.count('B')+2*p.count('R')+4*p.count('Q'))
 bucket='early' if n>=19 else 'middle' if n>=9 else 'late'
 if r.get('phase_bucket') is not None:
  assert r['material_phase']==n and r['phase_bucket']==bucket
 return bucket
def link(src,dst):
 try:os.link(src,dst)
 except OSError:shutil.copyfile(src,dst)
 assert digest(src)==digest(dst)
def lines(path):
 if path.suffix=='.gz':
  with gzip.open(path,'rt')as f:yield from (s.strip()for s in f if s.strip())
 else:
  with path.open()as f:yield from (s.strip()for s in f if s.strip())
def split_summary(shards):
 return {s:{'records':sum(x['records']for x in shards if x['split']==s),'positions':sum(x['positions']for x in shards if x['split']==s),'static_records':sum(x.get('kinds',{}).get('static',0)for x in shards if x['split']==s),'ranking_records':sum(x.get('kinds',{}).get('ranking',0)for x in shards if x['split']==s)}for s in SPLITS}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ['replay','public','deep','encoder','benchmark-protected','deep-protected','out']:p.add_argument('--'+k,required=True,type=pathlib.Path)
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);broot=a.out/'B-full';aroot=a.out/'A-public-replay';broot.mkdir();aroot.mkdir()
 components={k:getattr(a,k).resolve()for k in ['replay','public','deep']}
 info={k:read_json(v/'dataset.json')for k,v in components.items()}
 assert all(j['schema']==ENCODED for j in info.values())
 assert info['public'].get('complete',True), 'Public component is not finalized'
 assert all(x['split']=='train' for x in info['public']['shards'])
 assert all(any(x['split']==s for x in info['deep']['shards']) for s in SPLITS)
 assert all(any(x['split']==s for x in info['replay']['shards']) for s in SPLITS)
 db=sqlite3.connect(a.out/'merge-audit.sqlite')
 db.executescript("PRAGMA journal_mode=WAL;PRAGMA cache_size=-24576;PRAGMA synchronous=NORMAL;CREATE TABLE blocked(k TEXT PRIMARY KEY) WITHOUT ROWID;CREATE TABLE deep_keys(k TEXT PRIMARY KEY) WITHOUT ROWID;CREATE TABLE seen(k TEXT PRIMARY KEY,split TEXT,component TEXT) WITHOUT ROWID;CREATE TABLE games(g TEXT PRIMARY KEY,split TEXT) WITHOUT ROWID;CREATE TABLE roots(k TEXT,kind TEXT,component TEXT,PRIMARY KEY(k,kind,component)) WITHOUT ROWID;")
 for field,table in [('benchmark_protected','blocked'),('deep_protected','deep_keys')]:
  db.executemany(f'INSERT OR IGNORE INTO {table} VALUES(?)',((k,)for k in lines(getattr(a,field))));db.commit()
 protected=db.execute('SELECT count(*)FROM blocked').fetchone()[0];deep_protected=db.execute('SELECT count(*)FROM deep_keys').fetchone()[0]
 assert protected>12 and deep_protected>0
 def exists(table,k):return db.execute(f'SELECT 1 FROM {table} WHERE k=?',(k,)).fetchone()is not None
 shards=[];counts=collections.Counter();phases=collections.Counter();reasons=collections.Counter();source_hash={k:digest(v/'dataset.json')for k,v in components.items()}
 # Earlier gold and all generated deep holdouts take priority over public.
 # All new deep keys reserved out of replay and public regardless of split.
 for component in ['replay','deep','public']:
  root=components[component]
  for split in SPLITS:
   entries=[e for e in info[component]['shards']if e['split']==split]
   for idx,e in enumerate(entries):
    f=safe_relative(e['file'],root);rfile=safe_relative(e['records_file'],root)
    assert digest(f)==e['sha256'] and digest(rfile)==e['records_sha256']
    name=f'{component}-{split}-{idx:06d}'
    accepted=[];nrecords=0;npositions=0
    with rfile.open() as stream:
     for line in stream:
      r=json.loads(line);assert r['split']==split
      rk,ks,n=keys_for(r);nrecords+=1;npositions+=n;kind=r['kind'];counts[f'{component}:{split}:raw:{kind}']+=1
      if component=='public':
       assert r['source']=='public-lichess-cc0' and split=='train' and kind=='static' and r['depth']>=20 and r.get('group_unknown') and r.get('outcome')is None
      if component=='deep':assert r['source']=='original-generated' and kind=='ranking' and len(r['candidates'])>=2
      reason=None
      if any(exists('blocked',k) for k in ks):reason='benchmark_protection'
      elif component!='deep' and any(exists('deep_keys',k) for k in ks):reason='new_deep_reservation'
      else:
       old=[db.execute('SELECT split,component FROM seen WHERE k=?',(k,)).fetchone()for k in ks]
       if any(v is not None and v[0]!=split for v in old):reason='cross_split'
       elif component!='replay' and any(v is not None for v in old):reason='duplicate_position'
      if reason is None and db.execute('SELECT 1 FROM roots WHERE k=? AND kind=? AND component=?',(rk,kind,component)).fetchone():reason='duplicate_root'
      group=r['game']
      prev=db.execute('SELECT split FROM games WHERE g=?',(group,)).fetchone()
      if reason is None and prev and prev[0]!=split:reason='cross_split_game'
      if reason:
       reasons[f'{component}:{split}:{reason}']+=1
       continue
      db.execute('INSERT INTO roots VALUES(?,?,?)',(rk,kind,component))
      db.executemany('INSERT OR IGNORE INTO seen VALUES(?,?,?)',((k,split,component)for k in ks))
      db.execute('INSERT OR IGNORE INTO games VALUES(?,?)',(group,split))
      accepted.append(r);counts[f'{component}:{split}:accepted:{kind}']+=1;counts[f'{component}:{split}:encoded_positions']+=n
      phases[f'{component}:{split}:{kind}:{phase(r)}']+=1
    assert nrecords==e['records'] and npositions==e['positions'],(component,e,nrecords,npositions)
    if accepted:
     if len(accepted)==nrecords:
      item=dict(e);item['file']=name+'.npz';item['records_file']=name+'.jsonl';link(f,broot/item['file']);link(rfile,broot/item['records_file'])
     else:item=encode_part(broot,name,str(a.encoder.resolve()),accepted,split)
     item['component']=component;shards.append(item)
    db.commit()
    if idx%32==0 or idx==len(entries)-1:print(component,split,idx+1,'/',len(entries),'accepted last',len(accepted),'/',nrecords,flush=True)
 # sqlite primary key plus accepted insertion order enforce exact FEN and game disjointness.
 bmanifest={'schema':ENCODED,'settings':{'architecture':{'maps':42,'buckets':8,'input':21504},'encoder_sha256':digest(a.encoder)},'shards':shards,'splits':split_summary(shards),'source_components':source_hash,'benchmark_protected_sha256':digest(a.benchmark_protected),'deep_protected_sha256':digest(a.deep_protected),'whole_game_overlap':0,'cross_split_exact_fen_overlap':0}
 reject_summary=dict(reasons)
 assert all(bmanifest['splits'][s]['records'] for s in SPLITS)
 assert any(x['component']=='deep'and x['split']=='validation'for x in shards) and any(x['component']=='deep'and x['split']=='test'for x in shards)
 write_json_atomic(broot/'dataset.json',bmanifest)
 ashards=[x for x in shards if x['component']!='deep']
 for x in ashards:
  for k in ['file','records_file']:link(broot/x[k],aroot/x[k])
 amanifest=dict(bmanifest,shards=ashards,splits=split_summary(ashards),stage='A_PUBLIC_REPLAY_EXCLUDES_ALL_DEEP_KEYS')
 assert all(amanifest['splits'][s]['records'] for s in SPLITS)
 assert not any(x['component']=='deep'for x in amanifest['shards'])
 write_json_atomic(aroot/'dataset.json',amanifest)
 report={'stage_A_sha256':digest(aroot/'dataset.json'),'stage_B_sha256':digest(broot/'dataset.json'),'stage_A':amanifest['splits'],'stage_B':bmanifest['splits'],'components':source_hash,'counts':dict(counts),'phase_distribution':dict(phases),'rejected_records':reject_summary,'benchmark_protected_unique_fen4':protected,'deep_reserved_root_and_pv_fen4':deep_protected,'accepted_unique_fen4_including_rank_pv':db.execute('SELECT count(*) FROM seen').fetchone()[0],'accepted_known_groups_and_unknown_public_ids':db.execute('SELECT count(*) FROM games').fetchone()[0],'cross_split_position_overlap':0,'cross_split_game_overlap':0,'note':'FEN4 root/leaf/PV audit; prior same-split overlapping different kinds retained only for replay; no repeated presentations counted in unique dataset.'}
 write_json_atomic(a.out/'merge-report.json',report);db.close();print(json.dumps(report,indent=2))
if __name__=='__main__':main()
