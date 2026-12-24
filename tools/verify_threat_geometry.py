#!/usr/bin/env python3
"""Independently verify the first 66 geoposition inputs per perspective.
Covers attack and attack multiplicity, victims, loose men, mobility and king
zones with python-chess, not the engine's move tables or training extractor."""
import random,subprocess,sys
import chess
rng=random.Random(7319);boards=[chess.Board('r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 20'),chess.Board('7k/P7/8/8/8/8/7p/4K3 w - - 0 2')]
for first in list(boards):
    for m in first.legal_moves:
        if m.promotion or first.is_castling(m) or first.is_en_passant(m):
            child=first.copy(stack=False);child.push(m);boards.append(child)
for i in range(256):
    b=chess.Board()
    for _ in range(rng.randrange(96)):
        if b.is_game_over(claim_draw=True):break
        b.push(rng.choice(list(b.legal_moves)))
    boards.append(b)
inp='\n'.join(b.fen(en_passant='fen') for b in boards)+'\n'
out=subprocess.run([sys.argv[1],'threat-features'],input=inp,text=True,capture_output=True,check=True).stdout.splitlines()
for b,row in zip(boards,out,strict=True):
    f=list(map(int,row.split()[2:])); color=b.turn
    for side,start in [(color,0),(not color,96)]:
        ap=[[0]*7 for _ in range(2)]; union=[0,0];twice=[0,0];occ=[int(b.occupied_co[c]) for c in (False,True)]
        for c in (False,True):
            for p in chess.PIECE_TYPES:
                for s in b.pieces(p,c):
                    a=int(b.attacks(s));ap[c][p]|=a;twice[c]|=union[c]&a;union[c]|=a
        g=[0]*66
        for p in chess.PIECE_TYPES:
            for v in chess.PIECE_TYPES:g[6*(p-1)+(v-1)]=(ap[side][p]&int(b.pieces(v,not side))).bit_count()
            my=int(b.pieces(p,side));ring=int(chess.BB_KING_ATTACKS[b.king(not side)])
            g[36+p-1]=(union[not side]&my&~union[side]).bit_count()
            g[42+p-1]=(twice[not side]&my&~twice[side]).bit_count()
            g[48+p-1]=(ap[side][p]&~occ[side]&~ap[not side][chess.PAWN]).bit_count()
            g[54+p-1]=(ap[side][p]&ring).bit_count();g[60+p-1]=my.bit_count()
        assert g==f[start:start+66],(b.fen(),side,[(i,x,y) for i,(x,y) in enumerate(zip(g,f[start:start+66])) if x!=y])
print(f'{len(boards)} positions x two perspectives x 66 independent relation features verified')
