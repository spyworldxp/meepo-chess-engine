#!/usr/bin/env python3
"""Use an unmodified official Pawnocchio release as a UCI-only position teacher."""
import argparse,collections,hashlib,json,os,queue,statistics,subprocess,threading,time
from pathlib import Path
import chess
P=argparse.ArgumentParser()
P.add_argument('engine',type=Path); P.add_argument('positions',type=Path); P.add_argument('output',type=Path); P.add_argument('provenance',type=Path)
A=P.parse_args(); root=A.output.parent
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(A.engine)=='4c8b88c2d1f8140b738a3dbbfe65837dbe8c5ff0357f89b54031e003fa4b8fcd'
records=[json.loads(x) for x in A.positions.read_text().splitlines()]; assert len(records)==len({r['id'] for r in records})
engine=subprocess.Popen([str(A.engine.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
q=queue.Queue()
def drain():
 for line in engine.stdout:q.put(line.rstrip('\n'))
 q.put(None)
threading.Thread(target=drain,daemon=True).start()
def say(s):engine.stdin.write(s+'\n');engine.stdin.flush()
def wait_until(s):
 lines=[]; limit=time.monotonic()+20
 while time.monotonic()<limit:
  l=q.get(timeout=max(.01,limit-time.monotonic()))
  if l is None:raise RuntimeError('engine exited')
  lines.append(l)
  if l.split(' ',1)[0]==s:return lines
 raise TimeoutError(s)
opts={'Threads':1,'Hash':16,'Contempt':0,'SoftNodes':'false','NormalizeEval':'true','Minimal':'false','UCI_Chess960':'false','UCI_ShowWDL':'false'}
def analyse(fen):
 b=chess.Board(fen)
 if not b.is_valid() or b.is_game_over():raise ValueError('illegal or terminal root')
 say('ucinewgame');say('isready');wait_until('readyok');say('position fen '+fen);say('go nodes 8192')
 lines=wait_until('bestmove');bm=chess.Move.from_uci(lines[-1].split()[1]); assert bm in b.legal_moves
 eligible=[];max_nodes=0
 for l in lines[:-1]:
  z=l.split()
  if 'nodes' in z:max_nodes=max(max_nodes,int(z[z.index('nodes')+1]))
  if not all(k in z for k in ('depth','score','nodes','pv')) or 'lowerbound' in z or 'upperbound' in z:continue
  pv=z[z.index('pv')+1:]
  if pv and pv[0]==bm.uci():eligible.append((z,pv))
 if not eligible:raise ValueError('no exact scored PV matching actual bestmove')
 z,pv=eligible[-1]; verify=b.copy(stack=False)
 for mv in pv:verify.push(verify.parse_uci(mv))
 i=z.index('score'); t=z[i+1]; v=int(z[i+2]);assert t in ('cp','mate')
 return dict(cp=v if t=='cp' else None,mate=v if t=='mate' else None,bestmove=bm.uci(),depth=int(z[z.index('depth')+1]),nodes=max_nodes)
begin=time.monotonic(); expected=collections.Counter(); failures=[]; node=[]; depth=[]; count=0
try:
 say('uci');iden=wait_until('uciok'); assert 'id name pawnocchio 2.0.1' in iden
 for k,v in opts.items():say('setoption name '+k+' value '+str(v))
 say('isready');wait_until('readyok')
 for fen in ['7k/5Q2/6K1/8/8/8/8/8 w - - 0 1','8/8/8/8/8/6k1/5q2/7K b - - 0 1']:
  t=analyse(fen); b=chess.Board(fen);b.push_uci(t['bestmove']); assert t['mate']==1 and b.is_checkmate(),(fen,t)
 print('UCI white and black mate-in-one verified',flush=True)
 tmp=A.output.with_suffix('.jsonl.partial')
 with tmp.open('w') as f:
  for idx,r in enumerate(records):
   try:y=analyse(r['fen'])
   except ValueError as e:
    failures.append(dict(id=r['id'],reason=str(e)));continue
   row=dict(id=r['id'],fen=r['fen'],**y)
   print(json.dumps(row,separators=(',',':')),file=f);count+=1;depth.append(y['depth']);node.append(y['nodes']);expected['mate' if y['mate'] is not None else 'cp']+=1
   if count%256==0:f.flush();print(f'{count} labels verified',flush=True)
  f.flush();os.fsync(f.fileno())
 os.replace(tmp,A.output)
 prov=dict(teacher='Pawnocchio',version='2.0.1',release='https://github.com/JonathanHallstrom/pawnocchio/releases/tag/v2.0.1',source='https://github.com/JonathanHallstrom/pawnocchio',source_commit='2903efa6652d1b00d0bdd2fb5983ba35165e9282',engine_asset='https://github.com/JonathanHallstrom/pawnocchio/releases/download/v2.0.1/pawnocchio-2.0.1-linux-x86_64_v3',engine_sha256=sha(A.engine),official_release_digest_verified=True,license='Upstream engine code GPLv3; upstream artwork CC-BY-ND 4.0. Teacher runs unmodified as separate UCI process; no third-party binaries, networks or artwork bundled in Meepo.',network='embedded network unmodified, pinned by official binary SHA-256; not imported into Meepo',options=opts,nodes_requested=8192,score_pov='root side to move; NormalizeEval=true; centipawns and mate plies-in-moves fields remain separate (mate N is UCI mate in N moves)',node_semantics='maximum nodes actually reported by teacher at this root',contract='new UCI game and readiness before each FEN; select last non-bound scored PV matching actual legal bestmove; independently check PV legality; no labels synthesized',python_chess_version=chess.__version__,positions_sha256=sha(A.positions),driver_sha256=sha(Path(__file__)),labels_sha256=sha(A.output),records_input=len(records),records_labeled=count,failures=failures,score_counts=dict(expected),depth_min=min(depth),depth_median=statistics.median(depth),depth_max=max(depth),nodes_min=min(node),nodes_max=max(node),nodes_sum=sum(node),elapsed_seconds=round(time.monotonic()-begin,2),smoke='White and black mate-in-one both verified on legal board')
 A.provenance.write_text(json.dumps(prov,indent=2)+'\n')
 print(json.dumps(prov),flush=True)
finally:
 try:say('quit');engine.wait(timeout=4)
 except (OSError,subprocess.TimeoutExpired):engine.kill();engine.wait()
