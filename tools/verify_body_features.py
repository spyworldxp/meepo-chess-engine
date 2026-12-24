#!/usr/bin/env python3
"""Independent Python-chess geometry oracle for all 42 sparse maps."""
import argparse,random
import chess
import numpy as np
from body_data import encode,F,read

def maps(b):
    out=[]
    pa={};kn={}
    for color in (chess.WHITE,chess.BLACK):
        pa[color]=set();kn[color]=set()
        for s in b.pieces(chess.PAWN,color):pa[color].update(b.attacks(s))
        for s in b.pieces(chess.KNIGHT,color):kn[color].update(b.attacks(s))
    for color in (chess.WHITE,chess.BLACK):
        enemy=not color
        pm=[set(b.pieces(i,color))for i in range(1,7)]
        p=pm[0];e=set(b.pieces(chess.PAWN,enemy))
        pf={chess.square_file(s)for s in p};ef={chess.square_file(s)for s in e}
        minor=pm[1]|pm[2];heavy=pm[3]|pm[4]
        passed={s for s in p if not any(abs(chess.square_file(t)-chess.square_file(s))<=1 and (chess.square_rank(t)>chess.square_rank(s)if color else chess.square_rank(t)<chess.square_rank(s))for t in e)}
        isolated={s for s in p if not {chess.square_file(s)-1,chess.square_file(s)+1}&pf}
        doubled={s for s in p if sum(chess.square_file(t)==chess.square_file(s)for t in p)>1}
        ring=set(chess.SquareSet(chess.BB_KING_ATTACKS[b.king(color)]))
        out.extend(pm+[passed,isolated,doubled,p&pa[color],minor&pa[enemy],heavy&pa[enemy],minor&kn[enemy],heavy&kn[enemy],p&pa[enemy],(minor|heavy)&pa[color],{s for s in heavy if chess.square_file(s)not in pf|ef},{s for s in heavy if chess.square_file(s)in ef-pf},ring&pa[enemy],ring&kn[enemy],ring&p])
    return out
def expected(b,side):
    rankflip=0 if side else 56;k0=b.king(side)^rankflip
    flip=rankflip^(7 if k0%8>=4 else 0);k=b.king(side)^flip
    r=k//8;bucket=(0 if r==0 else 1 if r==1 else 2 if r<4 else 3)*2+int(k%8>=2)
    out=[]
    for i,m in enumerate(maps(b)):
        c=i//21;typ=i%21;kind=(c^(0 if side else 1))*21+typ
        out.extend(bucket*F+kind*64+(s^flip)for s in m)
    return sorted(out)
def main():
    p=argparse.ArgumentParser();p.add_argument('encoder');p.add_argument('data');p.add_argument('--count',type=int,default=512);a=p.parse_args()
    rng=random.Random(97223);rows=read(a.data);fens=[r['fen']for r in rng.sample(rows,min(a.count,len(rows)))]
    # Extra independently generated legal transitions, including arbitrary
    # cache jumps between games, not only the training distribution.
    b=chess.Board()
    for i in range(256):
        if b.is_game_over()or i%47==0:b=chess.Board()
        b.push(rng.choice(list(b.legal_moves)));fens.append(b.fen())
    x,_,phase=encode(a.encoder,fens)
    for i,fen in enumerate(fens):
        b=chess.Board(fen)
        for j,s in enumerate([b.turn,not b.turn]):
            assert x[2*i+j].indices.tolist()==expected(b,s),(fen,s)
        ph=min(24,sum((0,0,1,1,2,4,0)[pc.piece_type]for pc in b.piece_map().values()))
        assert phase[i]==ph
    print(f'Independent geometry/king bucket parity {len(fens)} positions, {len(fens)*2} perspectives')
if __name__=='__main__':main()
