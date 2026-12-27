#!/usr/bin/env python3
"""Replay training and counterfactual positions and all teacher PVs without importing the labeler."""
import argparse,gzip,hashlib,json
from pathlib import Path
import chess,chess.pgn

def canon(b):return min(' '.join(x.fen().split()[:4]) for x in (b,b.mirror()))
def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=a.root;games=[]
    with (d/'training-games.pgn').open() as f:
        while (g:=chess.pgn.read_game(f)):
            assert not g.errors; b=g.board();bs=[b.copy(stack=False)];ms=[]
            for m in g.mainline_moves():assert b.is_legal(m);ms.append(m.uci());b.push(m);bs.append(b.copy(stack=False))
            games.append((g.headers,ms,bs))
    seen=set();gids=set();kinds={};forced=0
    with gzip.open(d/'labels.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line);gid=r['game_id'];gids.add(gid);h,ms,bs=games[gid];op=int(h['OpeningID']);p=r['root_ply'];assert op==r['opening_id'] and r['split']==('train' if op<80 else 'validation' if op<90 else 'test');assert ms[p]==r['actual_move']; b=bs[p].copy(stack=False);kind=r['kind'];kinds[kind]=kinds.get(kind,0)+1
            if kind!='trajectory_root':assert kind in ('teacher_child','actual_child');assert canon(b)==r['parent_canonical'];b.push_uci(r['child_move']);assert r['child_move']==(r['actual_move'] if kind=='actual_child' else r['parent_teacher_move'])
            assert b.fen()==r['fen'] and canon(b)==r['canonical_position'] and canon(b) not in seen;seen.add(canon(b)); assert r['side_to_move']==('white' if b.turn else 'black')
            for label in [r]+([r['forced_actual']] if 'forced_actual' in r else []):
                assert len(label['teacher_wdl'])==3 and min(label['teacher_wdl'])>=0 and sum(label['teacher_wdl'])==1000;assert label['teacher_pv'][0]==label['teacher_top_move'];tmp=b.copy(stack=False)
                for move in label['teacher_pv']:tmp.push_uci(move)
            if 'forced_actual' in r:forced+=1;assert r['actual_move']==r['forced_actual']['teacher_top_move']
    assert len(games)==len(gids)==200; lab=d/'labels.jsonl.gz';manifest=json.loads((d/'labels-summary.json').read_bytes());sha=hashlib.sha256(lab.read_bytes()).hexdigest();assert len(seen)==manifest['label_output_rows'] and sha==manifest['dataset_sha256'];out={'source_games':len(gids),'verified_unique_positions':len(seen),'forced_teacher_variants':forced,'verified_kind_counts':kinds,'dataset_sha256':sha,'canonical_mirror_overlap':0};print(out);a.out.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
