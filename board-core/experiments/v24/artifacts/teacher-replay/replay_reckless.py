"""Independent raw-UCI replay. Usage: python replay_reckless.py OUTPUT_DIR BINARY"""
import json,sys,subprocess,re,random,pathlib,hashlib
import chess
base=pathlib.Path(sys.argv[1]); data=[json.loads(x) for x in (base/'reckless.jsonl').read_text().splitlines()]
p=subprocess.Popen([sys.argv[2]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
def send(c):p.stdin.write(c+'\n');p.stdin.flush()
def read(): x=p.stdout.readline(); assert x, 'unexpected engine exit'; return x.rstrip()
def until(x):
    while read()!=x: pass
def go(fen):
    board=chess.Board(fen);send('ucinewgame');send('isready');until('readyok')
    send('position fen '+fen);send('go nodes 8192')
    candidates=[]; maxnodes=0
    while True:
        words=read().split()
        if not words: continue
        if words[0]=='bestmove':
            move=words[1];board.parse_uci(move);break
        if words[0]!='info': continue
        if 'nodes' in words: maxnodes=max(maxnodes,int(words[words.index('nodes')+1]))
        if not all(k in words for k in ('depth','pv','score')) or any(k in words for k in ('upperbound','lowerbound')):continue
        score=words.index('score'); pv=words.index('pv')
        candidates.append((int(words[words.index('depth')+1]),words[score+1],int(words[score+2]),words[pv+1]))
    valid=[x for x in candidates if x[-1]==move]
    maxdepth=max(x[0] for x in valid)
    d,k,s,m=next(x for x in reversed(valid) if x[0]==maxdepth)
    return {'depth':d,'bestmove':m,'cp':s if k=='cp' else None,'mate':s if k=='mate' else None,'nodes':maxnodes}
try:
    send('uci');until('uciok');send('setoption name Hash value 16');send('setoption name Threads value 1');send('isready');until('readyok')
    rand=random.Random(240027); m=rand.sample(data,40)
    for row in m:
        act=go(row['fen']); assert all(act[k]==row[k] for k in act),(row,act)
    b=chess.Board('7k/8/5KQ1/8/8/8/8/8 w - - 0 1'); mates=[]
    for brd in (b,b.mirror()):
        obs=go(brd.fen()); assert obs['mate']==1; brd.push_uci(obs['bestmove']);assert brd.is_checkmate();mates.append(obs)
    result={'sample_n':len(m),'ids':[x['id'] for x in m],'exact_fields':['depth','bestmove','cp','mate','nodes'],'known_stm_positive_mate_in_one_white_and_black':mates,'output_sha256':hashlib.sha256((base/'reckless.jsonl').read_bytes()).hexdigest()}
    (base/'reckless-replay.json').write_text(json.dumps(result,indent=2)+'\n')
    print('40/40 seeds exactly reproduced via independent raw-UCI; both mirrored mate-in-one tests legal and scored +1:',mates)
finally:
    send('quit');p.wait(timeout=8)
