"""Stage 5 local preparation. Hold out whole V20 opening pairs; CC0 is train-only."""
import argparse, collections, hashlib, io, json
from pathlib import Path
import chess, chess.pgn
import numpy as np

def digest(b):
    return hashlib.sha256(b).hexdigest()

def key(fen):
    # Canonicalize oriented piece placement only, dropping rights, ep and clocks
    # deliberately: reserve even collisions after those distinctions are removed.
    # Fold color+rank swap (with side-to-move change), then horizontal reflection.
    board, turn = fen.split()[:2]
    ranks = board.split("/")
    if turn == "b":
        ranks = [r.swapcase() for r in reversed(ranks)]
    return min("/".join(ranks), "/".join(r[::-1] for r in ranks))

def encode(fen):
    board, turn = fen.split()[:2]
    squares = []
    kings = [None,None]
    for rank, row in enumerate(reversed(board.split("/"))):
        f = 0
        for c in row:
            if c.isdigit():
                f += int(c)
            else:
                color = int(c.islower()); kind = 'pnbrqk'.index(c.lower()); s = rank*8+f
                if kind == 5: kings[color] = s
                squares.append((color,kind,s)); f += 1
        assert f == 8
    assert len(squares) <= 32 and None not in kings
    i = np.full((2,32),768,dtype=np.int16)
    b = np.empty(2,dtype=np.int8)
    for v, perspective in enumerate([int(turn=="b"),int(turn!="b")]):
        flip = 56*perspective; king = kings[perspective]^flip
        b[v] = 2*int(king>=32) + int(king%8>=4)
        i[v,:len(squares)] = [(6*(color^perspective)+kind)*64+(s^flip) for color,kind,s in squares]
    mat = sum((1 if c==int(turn=="b") else -1)*[100,320,330,500,900,0][k] for c,k,s in squares)
    return i,b,mat

def run(a):
    a.out.mkdir(parents=True,exist_ok=False)
    sums, rejects = {},collections.Counter()
    rows={s:[] for s in ['train','validation','test']}
    owned={s:set() for s in rows}
    local={s:[] for s in rows}
    games={s:set() for s in rows}; opens={s:set() for s in rows}; lines={s:set() for s in rows}
    barred=set(); held_games=set(); opening_counts={}
    def add(split,fen,cp,source):
        i,b,m=encode(fen)
        rows[split].append((i,b,m,cp,source))
        owned[split].add(key(fen))
    for path in sorted((a.v20/'teacher').glob('G*.json')):
        bs=path.read_bytes(); sums['teacher/'+path.name]=digest(bs); g=json.loads(bs)
        s=g['split']; gid=g['game_id']; oid=g['opening_id']
        assert gid not in games[s]
        games[s].add(gid); opens[s].add(oid); lines[s].add(g['opening'])
        pg=(a.v20/'train'/(path.stem+'.pgn')).read_bytes()
        assert digest(pg)==g['pg_sha256']
        if s!='train':
            game=chess.pgn.read_game(io.StringIO(pg.decode()))
            assert not game.errors
            b=game.board(); held_games.add(key(b.fen()))
            for move in game.mainline_moves():
                b.push(move); held_games.add(key(b.fen()))
        for r in g['rows']:
            assert (r['split'],r['game_id'],r['opening_id'])==(s,gid,oid)
            assert (r['side_to_move']=='white') == (r['fen'].split()[1]=='w')
            if s!='train': held_games.add(key(r['fen']))
            if r['teacher_mate'] is None:
                local[s].append((r['fen'],int(r['teacher_cp'])))
            else:
                rejects['local_mate_'+s]+=1
    for x,y in [('train','validation'),('train','test'),('validation','test')]:
        assert not (games[x]&games[y] or opens[x]&opens[y] or lines[x]&lines[y])
    assert {s:len(v) for s,v in opens.items()}==dict(train=80,validation=10,test=10)
    for p in a.panel:
        raw=p.read_bytes(); sums['reserved/'+p.parent.name+'/'+p.name]=digest(raw)
        if p.suffix == '.epd':
            for line in raw.decode().splitlines():
                if line.strip(): barred.add(key(line))
        elif p.suffix == '.json':
            for o in json.loads(raw)['openings']:
                b=chess.Board(); barred.add(key(b.fen()))
                for m in (o['line'].split() if isinstance(o['line'],str) else o['line']):
                    b.push_uci(m); barred.add(key(b.fen()))
                assert b.fen().split()[:4] == o['fen'].split()[:4] or key(b.fen()) == key(o['fen'])
                barred.add(key(o['fen']))
        else: raise ValueError(p)
    seen=set(barred)
    for s in ('test','validation','train'):
        if s=='train': seen.update(held_games)
        for fen,cp in local[s]:
            k=key(fen)
            if k in seen: rejects['duplicate_or_reserved_local_'+s]+=1;continue
            seen.add(k); add(s,fen,cp,1)
    num_cc0=0
    for p in sorted(a.public.glob('public-v17-*.jsonl')):
        raw=p.read_bytes(); sha=digest(raw)
        manifest=json.loads(p.with_suffix('.manifest.json').read_bytes())
        assert manifest['sha256']==sha and manifest['license']=='CC0-1.0'
        sums['cc0/'+p.name]=sha
        for j,line in enumerate(raw.splitlines()):
            if j % a.stride: continue
            r=json.loads(line)
            assert r['source']=='public-lichess-cc0' and r['group_unknown'] and r['split']=='train'
            fen=r['fen']; k=key(fen)
            assert r['cp']==r['source_white_cp']*(1 if fen.split()[1]=='w' else -1)
            if k in seen: rejects['duplicate_or_reserved_public']+=1;continue
            seen.add(k); add('train',fen,int(r['cp']),0);num_cc0+=1
    assert num_cc0>0 and not (owned['train']&held_games)
    for s in rows: assert not (barred&owned[s])
    for x,y in [('train','validation'),('train','test'),('validation','test')]: assert not owned[x]&owned[y]
    for s,data in rows.items():
        i,b,m,cp,src=zip(*data)
        np.savez(a.out/(s+'.npz'),idx=np.stack(i),bucket=np.stack(b),mat=np.array(m,dtype='int16'),cp=np.array(cp,dtype='int32'),src=np.array(src,dtype='int8'))
    report=dict(sample_every_n_per_public_shard=a.stride,public_train=num_cc0,
                canonical_policy='normalize STM to white via rank and color flip, then min horizontal file reflection; omit rights, ep, clocks to additionally reject identical feature contexts; do not actually transform features or labels',
                local_games={s:len(v) for s,v in games.items()},local_openings={s:len(v) for s,v in opens.items()},
                heldout_game_and_teacher_keys=len(held_games),reserved_panel_and_prefix_keys=len(barred),
                per_split={s:len(v)for s,v in rows.items()},rejections=dict(rejects),train_intersection_heldout_or_panels=0,
                per_split_key_sha256={s:digest(('\n'.join(sorted(v))+'\n').encode())for s,v in owned.items()},
                input_hashes_sha256=digest(json.dumps(sums,sort_keys=True).encode()),source_hashes=sums)
    (a.out/'dataset.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='source_hashes'},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['v20','public','out']: p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--panel',nargs='+',type=Path,required=True)
    p.add_argument('--stride',type=int,default=4)
    run(p.parse_args())
