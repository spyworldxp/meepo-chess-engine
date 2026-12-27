#!/usr/bin/env python3
"""Pinned GaiaChess teacher. No network needed; isolated independent roots, exact STM UCI labels only."""
import argparse,hashlib,json,os,pathlib,queue,re,subprocess,threading,time,collections,statistics
import chess
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
SHA='ed32fddcb86436becb80b31a4f72dc40bfc3f8f7a799c645f7a18969e48f5046'
COMMIT='ef7a57d30c2b88357ee0fe041fa903f62698f65b'
OPTIONS={'Threads':1,'Hash':16,'OwnBook':'false','OnlineTB':'false','Skill Level':20,'UCI_LimitStrength':'false','NormalizeScore':'true','UseSoftNodes':'false','UCI_ShowWDL':'false'}
class UCI:
 def __init__(self,exe):
  self.p=subprocess.Popen([exe,'--no-gui'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=1,text=True)
  self.q=queue.Queue()
  def pump():
   for s in self.p.stdout: self.q.put(s.strip())
   self.q.put(None)
  threading.Thread(target=pump,daemon=True).start()
  self.send('uci'); self.hello=self.until('uciok',12)
  assert 'id name Gaia 4.5.2' in self.hello
  for k,v in OPTIONS.items():
   assert any(s.startswith('option name '+k+' type ') for s in self.hello),k
   self.send(f'setoption name {k} value {v}')
  self.send('isready'); self.until('readyok',12)
 def send(self,s):
  self.p.stdin.write(s+'\n'); self.p.stdin.flush()
 def until(self,s,limit):
  lines=[]; end=time.monotonic()+limit
  while True:
   line=self.q.get(timeout=max(0,end-time.monotonic()))
   if line is None: raise RuntimeError('engine ended, status='+str(self.p.poll()))
   lines.append(line)
   if line==s or line.startswith(s+' '): return lines
 def run(self,r,budget):
  b=chess.Board(r['fen']); assert b.is_valid() and not b.is_game_over()
  self.send('ucinewgame'); self.send('isready'); self.until('readyok',10)
  self.send('position fen '+r['fen']); self.send(f'go nodes {budget}')
  lines=self.until('bestmove',6)
  bm=lines[-1].split()[1]; best=b.parse_uci(bm); assert b.is_legal(best)
  valid=[]
  for line in lines[:-1]:
   t=line.split()
   if 'pv' not in t or 'score' not in t or 'lowerbound' in t or 'upperbound' in t: continue
   pv=t[t.index('pv')+1:]
   if not pv or pv[0]!=bm: continue
   vb=b.copy(stack=False)
   for m in pv: vb.push(vb.parse_uci(m))
   sk=t.index('score'); typ=t[sk+1]; val=int(t[sk+2]); assert typ in ('cp','mate')
   valid.append((typ,val,int(t[t.index('depth')+1]),int(t[t.index('nodes')+1])))
  if not valid: raise ValueError('no exact scored legal PV for bestmove '+bm+'; '+str(lines[-4:]))
  typ,val,d,n=valid[-1]
  return dict(id=r['id'],fen=r['fen'],cp=val if typ=='cp' else None,mate=val if typ=='mate' else None,bestmove=bm,depth=d,nodes=n)
 def close(self):
  if self.p.poll() is None:
   try:self.send('quit');self.p.wait(timeout=2)
   except Exception:self.p.terminate();self.p.wait(timeout=2)
def main():
 a=argparse.ArgumentParser();a.add_argument('executable',type=pathlib.Path);a.add_argument('positions',type=pathlib.Path);a.add_argument('output',type=pathlib.Path);a.add_argument('--nodes',type=int,default=8192);args=a.parse_args()
 if digest(args.executable)!=SHA: raise SystemExit('binary checksum mismatch')
 rs=[json.loads(l) for l in args.positions.open()]; assert len({r['id'] for r in rs})==len(rs)
 e=UCI(str(args.executable.resolve())); start=time.monotonic(); good=[]; bad=[]
 try:
  with args.output.with_suffix('.partial').open('w') as w:
   for j,r in enumerate(rs):
    try: z=e.run(r,args.nodes)
    except Exception as ex:
     e.close(); e=UCI(str(args.executable.resolve()))
     try: z=e.run(r,args.nodes)
     except Exception as ex2:
      bad.append(dict(id=r['id'],error=repr(ex),retry=repr(ex2)));e.close();e=UCI(str(args.executable.resolve()));continue
    good.append(z); w.write(json.dumps(z,separators=(',',':'))+'\n')
    if (j+1)%256==0: w.flush();print(j+1,'/',len(rs),round(time.monotonic()-start,1),'s',flush=True)
  args.output.with_suffix('.partial').replace(args.output)
 finally:e.close()
 ds=[x['depth'] for x in good]; ns=[x['nodes'] for x in good]
 meta=dict(teacher='GaiaChess',version='4.5.2',id_name='Gaia 4.5.2',official_source='https://github.com/jromang/gaiachess',source_commit=COMMIT,tag='v4.5.2',binary_url='https://github.com/jromang/gaiachess/releases/download/v4.5.2/gaiachess-linux-universal',artifact_sha256=SHA,license='GPL-3.0-or-later (UCI_EngineAbout); engine not redistributed',network='GaiaNet-T9 embedded in pinned executable; not copied or redistributed',options=OPTIONS,variant='standard',search='go nodes '+str(args.nodes),reset='ucinewgame and isready on every root',hash_mb=16,threads=1,score_pov='side to move, normalized UCI centipawns or mate distance as emitted',result_policy='actual UCI bestmove; its last matching exact scored line; each PV checked with python-chess; no bound-only scores',nodes_definition='nodes from exact scored UCI line; not extrapolated',python_chess=chess.__version__,input_sha256=digest(args.positions),output_sha256=digest(args.output),driver_sha256=digest(__file__),input_rows=len(rs),complete_rows=len(good),failures=bad,cp_rows=sum(x['cp'] is not None for x in good),mate_rows=sum(x['mate'] is not None for x in good),summed_reported_nodes=sum(ns),minimum_nodes=min(ns) if ns else None,maximum_nodes=max(ns) if ns else None,depth_range=[min(ds),max(ds)] if ds else None,median_depth=statistics.median(ds) if ds else None,elapsed_sec=round(time.monotonic()-start,2))
 args.output.with_name(args.output.stem+'-provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta),flush=True)
 if bad: raise SystemExit(1)
if __name__=='__main__': main()
