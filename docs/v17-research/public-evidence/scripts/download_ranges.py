"""Resume the previously verified HTTP Range transfer, two low-rate bounded lanes."""
import concurrent.futures,hashlib,json,pathlib,re,subprocess,time
P=pathlib.Path.cwd()
URL='https://database.lichess.org/lichess_db_eval.jsonl.zst'
TAG='"6b0fc34a-54046f32a"'
SIZE=22553228074
CAP=500*2**20
CHUNK=16*2**20
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as s:
  for b in iter(lambda:s.read(2**20),b''):h.update(b)
 return h.hexdigest()
def header(h,start,end):
 s=h.read_text().replace('\r','').lower()
 assert 'http/2 206' in s or 'http/1.1 206' in s,s[:400]
 assert re.findall(r'^content-range: bytes (\d+)-(\d+)/(\d+)',s,re.M)[-1]==(str(start),str(end),str(SIZE))
 assert re.findall(r'^etag:\s*(.*)$',s,re.M)[-1]==TAG
def describe(f,h,start,requested_end,partial=False):
 header(h,start,requested_end);n=f.stat().st_size
 assert n and n<=requested_end-start+1
 if not partial:assert n==requested_end-start+1
 return dict(start=start,end=start+n-1,bytes=n,requested_end=requested_end,partial=partial,file=f.name,headers=h.name,sha256=sha(f))
def publish(items,done=False,error=None):
 at=0;out=[]
 for x in sorted(items,key=lambda x:x['start']):
  if x['start']!=at:break
  out.append(x);at=x['end']+1
 assert at<=CAP
 h=hashlib.sha256()
 for x in out:
  with (P/x['file']).open('rb') as f:
   for b in iter(lambda:f.read(2**20),b''):h.update(b)
 j=dict(url=URL,license='CC0-1.0',etag=TAG,last_modified_http='Wed, 02 Dec 2026 07:05:46 GMT',archive_size=SIZE,max_compressed_bytes=CAP,contiguous_prefix_bytes=at,ranges=out,prefix_sha256=h.hexdigest(),complete_archive=False,download_done=done,error=error)
 (P/'archive.json.tmp').write_text(json.dumps(j,indent=2)+'\n');(P/'archive.json.tmp').replace(P/'archive.json')
 print('Contiguous verified received bytes',at,round(at/2**20,2),'MiB', 'done',done,flush=True)
def fetch(start,end):
 f=P/f'received-{start:012d}-{end:012d}.zst';h=f.with_suffix('.headers');tmp=f.with_suffix('.part')
 if f.exists():return [describe(f,h,start,end)]
 proc=subprocess.run(['curl','--fail','--silent','--show-error','--proto','=https','--connect-timeout','10','--max-time','240','--speed-time','35','--speed-limit','8192','--range',f'{start}-{end}','--max-filesize',str(end-start+1),'--header','If-Match: '+TAG,'--dump-header',str(h),'--output',str(tmp),URL])
 n=tmp.stat().st_size if tmp.exists() else 0
 if proc.returncode==0:
  x=describe(tmp,h,start,end);tmp.replace(f);x['file']=f.name;return [x]
 if proc.returncode in (18,28) and 0<n<end-start+1:
  # Preserve the exact delivered contiguous bytes and resume only missing bytes.
  x=describe(tmp,h,start,end,True)
  if (P/'stop-acquisition').exists():return [x]
  return [x]+fetch(start+n,end)
 raise RuntimeError(f'bounded HTTP range failed with {proc.returncode}, delivered bytes {n}')
def main():
 a=P/'range-000000000000-000033554431.zst';h=a.with_suffix('.headers')
 part=P/'range-000033554432-000100663295.part'
 items=[describe(a,h,0,33554431)]
 if part.exists() and part.stat().st_size:items.append(describe(part,part.with_suffix('.headers'),33554432,100663295,True))
 start=items[-1]['end']+1
 publish(items)
 chunks=[(x,min(x+CHUNK,CAP)-1)for x in range(start,CAP,CHUNK)]
 nextidx=0;pending={};error=None
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
  while nextidx<len(chunks) or pending:
   while nextidx<len(chunks) and len(pending)<2 and not (P/'stop-acquisition').exists() and not error:
    chunk=chunks[nextidx];nextidx+=1;pending[ex.submit(fetch,*chunk)]=chunk
   if not pending:break
   completed,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in completed:
    chunk=pending.pop(f)
    try:items.extend(f.result());print("Verified requested range",*chunk,flush=True)
    except Exception as e:error=str(e);print("Range failed",chunk,error,flush=True)
   publish(items)
 publish(items,True,error)
 if error:raise RuntimeError(error)
if __name__=='__main__':main()
