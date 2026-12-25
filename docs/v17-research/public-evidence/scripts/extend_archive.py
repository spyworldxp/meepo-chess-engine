import argparse, hashlib, json, os, pathlib, re, shutil, subprocess
P=pathlib.Path.cwd()
BASE=pathlib.Path(os.environ['MEEPO_V15_KIT_ROOT'])
URL="https://database.lichess.org/lichess_db_eval.jsonl.zst"
CAP=500*2**20
TAG='"6b0fc34a-54046f32a"'
SIZE=22553228074
START=33554432
def digest(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def validate(path,start,end,body):
 s=path.read_text().replace("\r","").lower()
 assert 'http/2 206' in s or 'http/1.1 206' in s,s[:500]
 m=re.findall(r'^content-range: bytes (\d+)-(\d+)/(\d+)',s,re.M)
 assert m[-1]==(str(start),str(end),str(SIZE)),(m,start,end)
 assert re.findall(r'^etag:\s*(.*)$',s,re.M)[-1]==TAG
 assert body.stat().st_size==end-start+1,(body,body.stat().st_size)
 return {'start':start,'end':end,'bytes':end-start+1,'sha256':digest(body),'file':body.name,'headers':path.name}
def main():
 p=argparse.ArgumentParser();p.add_argument('mib',type=int);a=p.parse_args()
 limit=a.mib*2**20;assert START<=limit<=CAP
 src=P/'range-000000000000-000033554431.zst'
 hdr=src.with_suffix('.headers')
 if not src.exists():
  shutil.copyfile(BASE/'lichess-prefix-32MiB.zst',src)
  shutil.copyfile(BASE/'lichess-prefix.headers',hdr)
 assert (P/'probe.bin').read_bytes()==src.open('rb').read(1)
 items=[validate(hdr,0,START-1,src)]
 at=START
 while at<limit:
  end=min(at+64*2**20,limit)-1
  f=P/f'range-{at:012d}-{end:012d}.zst';h=f.with_suffix('.headers')
  if not f.exists():
   tmp=f.with_suffix('.part')
   # Limit each HTTP transfer; no fallback to a whole archive. Refuse any redirect or changed version.
   cmd=['curl','--fail','--silent','--show-error','--proto','=https','--connect-timeout','10','--max-time','100','--speed-time','20','--speed-limit','32768','--range',f'{at}-{end}','--max-filesize',str(end-at+1),'--header','If-Match: '+TAG,'--dump-header',str(h),'--output',str(tmp),URL]
   subprocess.run(cmd,check=True);validate(h,at,end,tmp);tmp.replace(f)
  items.append(validate(h,at,end,f));at=end+1
  print(f'Range verified: through {at/2**20:.0f} MiB',flush=True)
 info=dict(url=URL,license='CC0-1.0',etag=TAG,last_modified_http='Wed, 02 Dec 2026 07:05:46 GMT',archive_size=SIZE,contiguous_prefix_bytes=at,ranges=items,complete_archive=False,max_compressed_bytes=CAP)
 allhash=hashlib.sha256()
 for it in items:
  with (P/it['file']).open('rb')as f:
   for x in iter(lambda:f.read(1<<20),b''):allhash.update(x)
 info['prefix_sha256']=allhash.hexdigest()
 (P/'archive.json.tmp').write_text(json.dumps(info,indent=2)+'\n');(P/'archive.json.tmp').replace(P/'archive.json')
 print("Contiguous verified compressed prefix:",at,"SHA256",info['prefix_sha256'],flush=True)
if __name__=='__main__':main()
