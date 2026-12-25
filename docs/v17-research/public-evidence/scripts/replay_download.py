"""Optional exact bounded replay of the original observed bytes, if archive version still exists."""
from pathlib import Path
import argparse,hashlib,json,re,shutil,subprocess
def digest(path):
 with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('package',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
 meta=json.loads((a.package/'archive.json').read_text());d=a.destination;d.mkdir(exist_ok=False)
 assert meta['url']=='https://database.lichess.org/lichess_db_eval.jsonl.zst'and not meta['complete_archive']
 assert meta['contiguous_prefix_bytes']<=500*2**20
 at=0;combined=hashlib.sha256()
 for frag in meta['ranges']:
  start,end,n=frag['start'],frag['end'],frag['bytes']
  assert start==at and end-start+1==n and end<meta['archive_size']
  assert Path(frag['file']).name==frag['file'] and Path(frag['headers']).name==frag['headers']
  dst=d/frag['file'];tmp=dst.with_suffix('.replay-part');h=dst.with_suffix('.replay-headers')
  subprocess.run(['curl','--fail','--silent','--show-error','--proto','=https','--connect-timeout','10','--max-time','600','--range',f'{start}-{end}','--max-filesize',str(n),'--header','If-Match: '+meta['etag'],'--dump-header',str(h),'--output',str(tmp),meta['url']],check=True)
  s=h.read_text().replace('\r','').lower()
  assert 'http/2 206' in s or 'http/1.1 206' in s
  assert re.findall(r'^content-range: bytes (\d+)-(\d+)/(\d+)',s,re.M)[-1]==(str(start),str(end),str(meta['archive_size']))
  assert re.findall(r'^etag:\s*(.*)$',s,re.M)[-1]==meta['etag'].lower()
  assert tmp.stat().st_size==n and digest(tmp)==frag['sha256']
  with tmp.open('rb')as f:
   for block in iter(lambda:f.read(2**20),b''):combined.update(block)
  tmp.replace(dst);at=end+1
  shutil.copyfile(a.package/'http-headers'/frag['headers'],d/frag['headers'])
  print('Verified exact fragment',start,end,flush=True)
 assert at==meta['contiguous_prefix_bytes']and combined.hexdigest()==meta['prefix_sha256']
 shutil.copyfile(a.package/'archive.json',d/'archive.json')
 print('Verified same bounded original prefix',at,meta['prefix_sha256'])
if __name__=='__main__':main()
