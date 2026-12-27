//! Orthodox chess move generation. Every candidate, including en passant, is
//! checked against the *resulting* board. Transiting a check while castling is
//! forbidden too, and is handled separately before the castle is emitted.

use crate::*;

/// No per-node allocation. Even 16 queens, each granted all 27 destinations,
/// would not fill this buffer; our FEN reader limits each side to 16 pieces.
#[derive(Clone)]
pub struct MoveList {
    moves: [Move; 512],
    len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self {
            moves: [Move::default(); 512],
            len: 0,
        }
    }
}

impl MoveList {
    #[inline]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    /// Isolate helper search order without adding, dropping or modifying moves.
    pub(crate) fn rotate(&mut self, offset: usize) {
        if self.len > 1 {
            self.moves[..self.len].rotate_left(offset % self.len);
        }
    }

    #[inline]
    fn push(&mut self, from: u8, to: u8, flag: u8) {
        self.moves[self.len] = Move::new(from, to, flag);
        self.len += 1;
    }

    #[inline]
    fn pawn_landing(&mut self, from: u8, to: u8) {
        if !(8..56).contains(&to) {
            for flag in [PROM_N, PROM_B, PROM_R, PROM_Q] {
                self.push(from, to, flag);
            }
        } else {
            self.push(from, to, NORMAL);
        }
    }
}

#[inline]
fn next_square(bb: &mut u64) -> u8 {
    debug_assert_ne!(*bb, 0);
    let sq = bb.trailing_zeros() as u8;
    *bb &= *bb - 1;
    sq
}

impl Position {
    fn pseudo_moves(&self) -> MoveList {
        let mut list = MoveList::default();
        let us = self.side;
        let them = us ^ 1;
        let own = self.occ[us as usize];
        let enemy = self.occ[them as usize];
        let occupied = own | enemy;
        let enemy_king = self.bb[them as usize][KING as usize];
        let capture_targets = enemy & !enemy_king;
        let available = !(own | enemy_king);
        let step: i8 = if us == WHITE { 8 } else { -8 };
        let initial_rank = if us == WHITE { 1 } else { 6 };
        let ep_from_rank = if us == WHITE { 4 } else { 3 };

        let mut pawns = self.bb[us as usize][PAWN as usize];
        while pawns != 0 {
            let from = next_square(&mut pawns);
            // A pawn on rank 1 or 8 is rejected by the FEN reader.
            let one = (from as i8 + step) as u8;
            if self.squares[one as usize] == EMPTY {
                list.pawn_landing(from, one);
                if from / 8 == initial_rank {
                    let two = (one as i8 + step) as u8;
                    if self.squares[two as usize] == EMPTY {
                        list.push(from, two, DOUBLE);
                    }
                }
            }
            let diagonals = attacks::pawn(us, from);
            let mut captures = diagonals & capture_targets;
            while captures != 0 {
                list.pawn_landing(from, next_square(&mut captures));
            }
            if let Some(ep) = self.ep {
                if from / 8 == ep_from_rank
                    && diagonals & (1u64 << ep) != 0
                    && self.squares[ep as usize] == EMPTY
                    && self.squares[(ep as i8 - step) as usize] == piece(them, PAWN)
                {
                    list.push(from, ep, EN_PASSANT);
                }
            }
        }

        for role in [KNIGHT, BISHOP, ROOK, QUEEN, KING] {
            let mut pieces = self.bb[us as usize][role as usize];
            while pieces != 0 {
                let from = next_square(&mut pieces);
                let attacks = match role {
                    KNIGHT => attacks::knight(from),
                    BISHOP => attacks::bishop(from, occupied),
                    ROOK => attacks::rook(from, occupied),
                    QUEEN => attacks::rook(from, occupied) | attacks::bishop(from, occupied),
                    KING => attacks::king(from),
                    _ => unreachable!(),
                };
                let mut targets = attacks & available;
                while targets != 0 {
                    list.push(from, next_square(&mut targets), NORMAL);
                }
            }
        }

        // Rights alone never conjure a rook. Require the actual corner rook,
        // all intervening squares (including b-file for a long castle), and
        // safe origin/transit. Destination safety is tested after make below.
        let base = if us == WHITE { 0u8 } else { 56 };
        let home = base + 4;
        let rights = (self.rights >> (2 * us)) & 3;
        if rights != 0
            && self.squares[home as usize] == piece(us, KING)
            && !self.attacked(home, them, occupied)
        {
            let without_king = occupied & !(1u64 << home);
            for (right, rook_file, gap, transit, dest) in
                [(1u8, 7u8, 0x60u64, 5u8, 6u8), (2u8, 0u8, 0x0eu64, 3u8, 2u8)]
            {
                if rights & right != 0
                    && self.squares[(base + rook_file) as usize] == piece(us, ROOK)
                    && occupied & (gap << base) == 0
                    && !self.attacked(base + transit, them, without_king)
                {
                    list.push(home, base + dest, CASTLE);
                }
            }
        }
        list
    }

    /// Return the legal moves without changing the supplied position.
    pub fn legal_moves(&mut self) -> MoveList {
        let us = self.side;
        let mut list = self.pseudo_moves();
        let mut count = 0;
        for i in 0..list.len {
            let m = list.moves[i];
            // This private legality probe never calls evaluate or exposes the child.
            let undo = self.make_internal::<false>(m);
            let legal = !self.in_check(us);
            self.unmake_internal::<false>(m, undo);
            if legal {
                list.moves[count] = m;
                count += 1;
            }
        }
        list.len = count;
        list
    }

    /// Count legal leaf positions at exactly `depth` plies. Even the last ply
    /// makes and unmakes each move, so depth-one tests exercise board updates.
    pub fn perft(&mut self, depth: u8) -> u64 {
        if depth == 0 {
            return 1;
        }
        let us = self.side;
        let mut total = 0;
        let candidates = self.pseudo_moves();
        for &m in candidates.as_slice() {
            let undo = self.make(m);
            if !self.in_check(us) {
                total += if depth == 1 { 1 } else { self.perft(depth - 1) };
            }
            self.unmake(m, undo);
        }
        total
    }
}
