//! Board state and reversible orthodox-chess moves.
//! Piece lists, square contents and position identity always change together.
use crate::{
    attacks, color, kind, piece, Move, BISHOP, BLACK, CASTLE, DOUBLE, EMPTY, EN_PASSANT, KING,
    KNIGHT, PAWN, QUEEN, ROOK, WHITE,
};

// Independent, deterministic keys for the 12×64 placements, four castling
// rights, side, and eight *legally capturable* en-passant files.
const RIGHTS_START: usize = 12 * 64;
const TURN: usize = RIGHTS_START + 4;
const EP_START: usize = TURN + 1;

const fn make_keys() -> [u64; EP_START + 8] {
    let mut keys = [0; EP_START + 8];
    let mut i = 0;
    let mut x: u64 = 0xc37f_e192_b582_4d61;
    while i < keys.len() {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        keys[i] = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        i += 1;
    }
    keys
}
static KEYS: [u64; EP_START + 8] = make_keys();

const fn make_rights_keys() -> [u64; 16] {
    let keys = make_keys();
    let mut out = [0; 16];
    let mut rights = 1;
    while rights < 16 {
        let mut bit = 0;
        while bit < 4 {
            if rights & (1 << bit) != 0 {
                out[rights] ^= keys[RIGHTS_START + bit];
            }
            bit += 1;
        }
        rights += 1;
    }
    out
}
const RIGHTS_KEYS: [u64; 16] = make_rights_keys();

#[inline]
fn piece_key(sq: u8, p: u8) -> u64 {
    let index = usize::from(color(p)) * 6 + usize::from(kind(p) - 1);
    KEYS[index * 64 + usize::from(sq)]
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Position {
    pub(crate) acc: crate::nnue::Acc,
    pub(crate) squares: [u8; 64],
    pub(crate) bb: [[u64; 7]; 2],
    pub(crate) occ: [u64; 2],
    pub(crate) side: u8,
    pub(crate) rights: u8,
    pub(crate) ep: Option<u8>,
    pub(crate) halfmove: u32,
    pub(crate) fullmove: u32,
    pub(crate) key: u64,
}

/// The release undo record saves irreversible metadata, not a copy of the board.
/// In debug the previous board is a separate oracle, never used to restore it.
pub(crate) struct Undo {
    key: u64,
    halfmove: u32,
    fullmove: u32,
    ep: Option<u8>,
    rights: u8,
    captured: u8,
    #[cfg(debug_assertions)]
    before: Position,
}
#[cfg(not(debug_assertions))]
const _: () = assert!(core::mem::size_of::<Undo>() <= 24);

// Moving from or capturing onto an original rook/king square revokes the
// corresponding rights. Promotions can never grant castling rights.
const fn castle_mask(sq: u8) -> u8 {
    match sq {
        0 => 15 ^ 2,
        4 => 15 ^ 3,
        7 => 15 ^ 1,
        56 => 15 ^ 8,
        60 => 15 ^ 12,
        63 => 15 ^ 4,
        _ => 15,
    }
}

/// Return the two rook squares for a castle encoded as a king move to g/c.
#[inline]
pub(crate) fn castle_rook(to: u8) -> (u8, u8) {
    match to {
        6 | 62 => (to + 1, to - 1),
        2 | 58 => (to - 2, to + 1),
        _ => unreachable!("invalid castling destination"),
    }
}

impl Position {
    pub(crate) fn empty() -> Self {
        Self {
            acc: Default::default(),
            squares: [EMPTY; 64],
            bb: [[0; 7]; 2],
            occ: [0; 2],
            side: WHITE,
            rights: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            key: 0,
        }
    }

    /// Insert into a known empty square (also used to build FEN positions).
    #[inline]
    pub(crate) fn put(&mut self, sq: u8, p: u8) {
        debug_assert_eq!(self.squares[sq as usize], EMPTY);
        let c = color(p) as usize;
        let k = kind(p) as usize;
        debug_assert!(c < 2 && (1..=6).contains(&k));
        let mask = 1u64 << sq;
        self.squares[sq as usize] = p;
        self.occ[c] |= mask;
        self.bb[c][k] |= mask;
        self.key ^= piece_key(sq, p);
    }

    #[inline]
    fn take(&mut self, sq: u8) -> u8 {
        let p = self.squares[sq as usize];
        debug_assert_ne!(p, EMPTY);
        let keep = !(1u64 << sq);
        self.squares[sq as usize] = EMPTY;
        self.occ[color(p) as usize] &= keep;
        self.bb[color(p) as usize][kind(p) as usize] &= keep;
        self.key ^= piece_key(sq, p);
        p
    }

    #[inline]
    fn relocate(&mut self, from: u8, to: u8) {
        let p = self.take(from);
        self.put(to, p);
    }

    /// A hypothetical occupancy can remove attackers and change line blockers.
    #[inline]
    pub(crate) fn attacked(&self, sq: u8, by: u8, occ: u64) -> bool {
        let b = &self.bb[by as usize];
        (attacks::pawn(by ^ 1, sq) & b[PAWN as usize]
            | attacks::knight(sq) & b[KNIGHT as usize]
            | attacks::king(sq) & b[KING as usize])
            & occ
            != 0
            || (attacks::rook(sq, occ) & (b[ROOK as usize] | b[QUEEN as usize])) & occ != 0
            || (attacks::bishop(sq, occ) & (b[BISHOP as usize] | b[QUEEN as usize])) & occ != 0
    }

    #[inline]
    pub fn in_check(&self, c: u8) -> bool {
        let king = self.bb[c as usize][KING as usize];
        debug_assert_eq!(king.count_ones(), 1);
        self.attacked(
            king.trailing_zeros() as u8,
            c ^ 1,
            self.occ[0] | self.occ[1],
        )
    }

    /// FEN keeps the target after a double push. Repetition identity keeps it
    /// only if this side can legally use it. Removing *both* pawns before the
    /// attack test handles horizontal discoveries as well as ordinary pins.
    #[inline]
    pub(crate) fn legal_ep_file(&self) -> Option<u8> {
        let to = self.ep?;
        let us = self.side;
        if to >> 3 != if us == WHITE { 5 } else { 2 } || self.squares[to as usize] != EMPTY {
            return None;
        }
        let victim = to ^ 8;
        if self.squares[victim as usize] != piece(us ^ 1, PAWN) {
            return None;
        }
        let mut candidates = attacks::pawn(us ^ 1, to) & self.bb[us as usize][PAWN as usize];
        if candidates == 0 {
            return None;
        }
        let king = self.bb[us as usize][KING as usize];
        if king.count_ones() != 1 {
            return None;
        }
        let king_sq = king.trailing_zeros() as u8;
        let base = ((self.occ[0] | self.occ[1]) & !(1u64 << victim)) | (1u64 << to);
        while candidates != 0 {
            let one = candidates & candidates.wrapping_neg();
            if !self.attacked(king_sq, us ^ 1, base & !one) {
                return Some(to & 7);
            }
            candidates &= candidates - 1;
        }
        None
    }

    #[inline]
    fn ep_key(&self) -> u64 {
        self.legal_ep_file()
            .map_or(0, |f| KEYS[EP_START + usize::from(f)])
    }

    /// Stack-only synthetic position. A pass gives up en passant and switches
    /// turn; zero the synthetic clock rather than advance the real game clock.
    pub(crate) fn after_null(&self) -> Self {
        debug_assert!(!self.in_check(self.side));
        let mut n = self.clone();
        n.key ^= self.ep_key() ^ KEYS[TURN];
        n.ep = None;
        n.side ^= 1;
        n.halfmove = 0;
        debug_assert_eq!(n.key, n.compute_key());
        n
    }

    /// Rebuild identity from contents, never from the running hash.
    pub fn compute_key(&self) -> u64 {
        let mut key = RIGHTS_KEYS[self.rights as usize] ^ self.ep_key();
        if self.side == BLACK {
            key ^= KEYS[TURN];
        }
        for (sq, &p) in self.squares.iter().enumerate() {
            if p != EMPTY {
                key ^= piece_key(sq as u8, p);
            }
        }
        key
    }

    pub fn key(&self) -> u64 {
        self.key
    }
    pub fn side_to_move(&self) -> u8 {
        self.side
    }

    #[cfg(debug_assertions)]
    fn assert_consistent(&self) {
        let mut bb = [[0u64; 7]; 2];
        let mut occ = [0u64; 2];
        for (sq, &p) in self.squares.iter().enumerate() {
            if p != EMPTY {
                let (c, k) = (color(p) as usize, kind(p) as usize);
                debug_assert!(c < 2 && (1..=6).contains(&k));
                bb[c][k] |= 1u64 << sq;
                occ[c] |= 1u64 << sq;
            }
        }
        debug_assert_eq!(bb, self.bb);
        debug_assert_eq!(occ, self.occ);
        debug_assert_eq!(occ[0] & occ[1], 0);
        debug_assert_eq!(self.compute_key(), self.key);
    }

    /// Internal interface: caller has validated the move or is testing a
    /// pseudo-legal move for king safety. Castles use king destination squares.
    pub(crate) fn make(&mut self, m: Move) -> Undo {
        self.make_internal::<true>(m)
    }
    pub(crate) fn make_internal<const TRACK: bool>(&mut self, m: Move) -> Undo {
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let capture_sq = if flag == EN_PASSANT { to ^ 8 } else { to };
        let captured = self.squares[capture_sq as usize];
        let undo = Undo {
            key: self.key,
            halfmove: self.halfmove,
            fullmove: self.fullmove,
            ep: self.ep,
            rights: self.rights,
            captured,
            #[cfg(debug_assertions)]
            before: self.clone(),
        };
        let us = self.side;
        self.key ^= self.ep_key() ^ RIGHTS_KEYS[self.rights as usize];
        self.ep = None;
        let moving = self.take(from);
        debug_assert_eq!(color(moving), us);
        if captured != EMPTY {
            debug_assert_eq!(color(captured), us ^ 1);
            self.take(capture_sq);
        }
        self.put(to, m.promoted().map_or(moving, |k| piece(us, k)));
        if flag == CASTLE {
            let (rf, rt) = castle_rook(to);
            debug_assert_eq!(self.squares[rf as usize], piece(us, ROOK));
            self.relocate(rf, rt);
        }
        self.rights &= castle_mask(from) & castle_mask(to);
        if flag == DOUBLE {
            self.ep = Some((from + to) / 2);
        }
        self.halfmove = if kind(moving) == PAWN || captured != EMPTY {
            0
        } else {
            self.halfmove.saturating_add(1)
        };
        if us == BLACK {
            self.fullmove = self.fullmove.saturating_add(1);
        }
        self.side = us ^ 1;
        self.key ^= KEYS[TURN] ^ RIGHTS_KEYS[self.rights as usize] ^ self.ep_key();
        if TRACK {
            self.update_acc::<false>(m, moving, captured);
        }
        #[cfg(debug_assertions)]
        self.assert_consistent();
        undo
    }

    pub(crate) fn unmake(&mut self, m: Move, u: Undo) {
        self.unmake_internal::<true>(m, u)
    }
    pub(crate) fn unmake_internal<const TRACK: bool>(&mut self, m: Move, u: Undo) {
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let us = self.side ^ 1;
        if flag == CASTLE {
            let (rf, rt) = castle_rook(to);
            self.relocate(rt, rf);
        }
        let moved = self.take(to);
        self.put(
            from,
            if m.promoted().is_some() {
                piece(us, PAWN)
            } else {
                moved
            },
        );
        if u.captured != EMPTY {
            self.put(if flag == EN_PASSANT { to ^ 8 } else { to }, u.captured);
        }
        self.side = us;
        self.rights = u.rights;
        self.ep = u.ep;
        self.halfmove = u.halfmove;
        self.fullmove = u.fullmove;
        self.key = u.key;
        if TRACK {
            self.update_acc::<true>(m, self.squares[from as usize], u.captured);
        }
        #[cfg(debug_assertions)]
        {
            self.assert_consistent();
            debug_assert_eq!(
                *self, u.before,
                "unmake did not restore the entire position"
            );
        }
    }
}

#[cfg(test)]
mod state_tests {
    use super::*;

    fn fixture(side: u8, ep: u8, men: &[(u8, u8, u8)]) -> Position {
        let mut p = Position::empty();
        for &(sq, c, k) in men {
            p.put(sq, piece(c, k));
        }
        p.side = side;
        p.ep = Some(ep);
        p.key = p.compute_key();
        p
    }

    #[test]
    fn repetition_excludes_horizontally_illegal_ep_for_both_colors() {
        for us in [WHITE, BLACK] {
            let rank = if us == WHITE { 32 } else { 24 };
            let opp_king = if us == WHITE { 56 } else { 0 };
            let target = (rank + 6) ^ 8;
            let mut p = fixture(
                us,
                target,
                &[
                    (rank + 4, us, KING),
                    (rank + 5, us, PAWN),
                    (rank + 6, us ^ 1, PAWN),
                    (rank + 7, us ^ 1, ROOK),
                    (opp_king, us ^ 1, KING),
                ],
            );
            let raw_key = p.key;
            assert_eq!(p.legal_ep_file(), None);
            p.ep = None;
            assert_eq!(raw_key, p.compute_key());
        }
    }

    #[test]
    fn repetition_includes_ep_when_one_of_two_capturers_is_pinned() {
        let mut p = fixture(
            WHITE,
            43,
            &[
                (4, WHITE, KING),
                (34, WHITE, PAWN),
                (36, WHITE, PAWN),
                (35, BLACK, PAWN),
                (60, BLACK, ROOK),
                (56, BLACK, KING),
            ],
        );
        assert_eq!(p.legal_ep_file(), Some(3));
        let old = p.clone();
        let pinned = Move::new(36, 43, EN_PASSANT);
        let back = p.make(pinned);
        assert!(p.in_check(WHITE));
        p.unmake(pinned, back);
        assert_eq!(p, old);
        let legal = Move::new(34, 43, EN_PASSANT);
        let back = p.make(legal);
        assert!(!p.in_check(WHITE));
        p.unmake(legal, back);
        assert_eq!(p, old);
        p.ep = None;
        assert_ne!(p.compute_key(), old.key);
    }

    #[test]
    fn ep_can_capture_current_pawn_checker() {
        let mut p = fixture(
            WHITE,
            43,
            &[
                (28, WHITE, KING),
                (36, WHITE, PAWN),
                (35, BLACK, PAWN),
                (56, BLACK, KING),
            ],
        );
        assert!(p.in_check(WHITE));
        assert_eq!(p.legal_ep_file(), Some(3));
        let mv = Move::new(36, 43, EN_PASSANT);
        let before = p.clone();
        let undo = p.make(mv);
        assert!(!p.in_check(WHITE));
        p.unmake(mv, undo);
        assert_eq!(p, before);
    }

    #[test]
    fn corner_capture_promotion_updates_rights_and_restores_every_field() {
        let mut p = Position::empty();
        for (sq, c, k) in [
            (4, WHITE, KING),
            (54, WHITE, PAWN),
            (63, BLACK, ROOK),
            (60, BLACK, KING),
        ] {
            p.put(sq, piece(c, k));
        }
        p.rights = 4;
        p.halfmove = 91;
        p.fullmove = 112;
        p.key = p.compute_key();
        let before = p.clone();
        for (flag, expected) in [
            (crate::PROM_N, KNIGHT),
            (crate::PROM_B, BISHOP),
            (crate::PROM_R, ROOK),
            (crate::PROM_Q, QUEEN),
        ] {
            let mv = Move::new(54, 63, flag);
            let undo = p.make(mv);
            assert_eq!(p.rights, 0);
            assert_eq!(p.halfmove, 0);
            assert_eq!(p.squares[63], piece(WHITE, expected));
            assert_eq!(p.key, p.compute_key());
            p.unmake(mv, undo);
            assert_eq!(p, before);
        }
    }
}
