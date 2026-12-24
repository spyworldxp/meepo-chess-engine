#!/usr/bin/env python3
"""Independent, generated mate-in-two oracle suite (python-chess)."""
import argparse
import random
import chess
import chess.engine


def winning_moves(board, attacker, plies):
    result=[]
    for move in board.legal_moves:
        board.push(move)
        if mate(board,attacker,plies-1):
            result.append(move)
        board.pop()
    return result


def mate(board,attacker,plies):
    if board.is_checkmate():
        return board.turn!=attacker
    if plies==0 or board.is_game_over(claim_draw=True):
        return False
    if board.turn==attacker:
        return bool(winning_moves(board,attacker,plies))
    for move in list(board.legal_moves):
        board.push(move)
        won=mate(board,attacker,plies-1)
        board.pop()
        if not won:
            return False
    return True


def cases(count,seed):
    rng=random.Random(seed)
    for piece in (chess.QUEEN,chess.ROOK):
        generated=0
        attempts=0
        while generated<count:
            attempts+=1
            if attempts>20000:
                raise RuntimeError("not enough generated mate positions")
            board=chess.Board(None);side=chess.WHITE if generated%2==0 else chess.BLACK
            edge=[sq for sq in range(64) if chess.square_file(sq) in (0,7) or chess.square_rank(sq) in (0,7)]
            defender=rng.choice(edge)
            nearby=[sq for sq in range(64) if 2<=chess.square_distance(sq,defender)<=4]
            attacker=rng.choice(nearby)
            extra=rng.choice([sq for sq in range(64) if sq not in (attacker,defender)])
            sq=[attacker,defender,extra]
            board.set_piece_at(sq[0],chess.Piece(chess.KING,side))
            board.set_piece_at(sq[1],chess.Piece(chess.KING,not side))
            board.set_piece_at(sq[2],chess.Piece(piece,side)); board.turn=side
            if not board.is_valid() or board.is_game_over(claim_draw=True):
                continue
            if winning_moves(board,side,1):
                continue
            winning=winning_moves(board,side,3)
            if winning and len(winning)<board.legal_moves.count():
                yield board,winning
                generated+=1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary")
    p.add_argument("--count",type=int,default=8,help="per material class")
    p.add_argument("--seed",type=int,default=93727)
    p.add_argument("--nodes",type=int,default=12000)
    a=p.parse_args()
    assert a.count>0 and a.nodes>0
    passes=total=0
    with chess.engine.SimpleEngine.popen_uci(a.binary) as engine:
        engine.configure({"Hash":16})
        for board,winning in cases(a.count,a.seed):
            selected=engine.play(board,chess.engine.Limit(nodes=a.nodes),game=object()).move
            ok=selected in winning
            passes+=int(ok);total+=1
            print(f"{'PASS' if ok else 'FAIL'} {board.fen()} got {selected} expected "
                  +",".join(m.uci() for m in winning),flush=True)
    print(f"Mate-in-two {passes}/{total}",flush=True)
    if passes!=total:
        raise SystemExit(1)

if __name__=="__main__":
    main()
