//! Independent orthodox chess board plus the Stage 2 single-threaded playing baseline.
mod attacks;
mod eval;
mod fen;
mod movegen;
mod nnue;
mod ordering;
mod position;
mod search;
mod tt;
mod uci_move;

pub use eval::{evaluate, is_material_draw};
pub use search::{
    search, Limits, SearchFeatures, SearchMemory, SearchResult, SearchStats, MATE, MAX_THREADS,
};

pub use fen::{FenError, START};
pub use movegen::MoveList;
pub use position::Position;

pub type Square = u8;
pub const WHITE: u8 = 0;
pub const BLACK: u8 = 1;
pub const EMPTY: u8 = 0;
pub const PAWN: u8 = 1;
pub const KNIGHT: u8 = 2;
pub const BISHOP: u8 = 3;
pub const ROOK: u8 = 4;
pub const QUEEN: u8 = 5;
pub const KING: u8 = 6;
pub(crate) const fn piece(c: u8, k: u8) -> u8 {
    k | (c << 3)
}
pub(crate) const fn kind(p: u8) -> u8 {
    p & 7
}
pub(crate) const fn color(p: u8) -> u8 {
    p >> 3
}
pub(crate) const NORMAL: u8 = 0;
pub(crate) const DOUBLE: u8 = 1;
pub(crate) const EN_PASSANT: u8 = 2;
pub(crate) const CASTLE: u8 = 3;
pub(crate) const PROM_N: u8 = 4;
pub(crate) const PROM_B: u8 = 5;
pub(crate) const PROM_R: u8 = 6;
pub(crate) const PROM_Q: u8 = 7;

#[derive(Default, Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Move(u16);

impl Move {
    pub(crate) const fn new(from: u8, to: u8, flag: u8) -> Self {
        Self(from as u16 | ((to as u16) << 6) | ((flag as u16) << 12))
    }
    pub const fn from(self) -> Square {
        (self.0 & 63) as u8
    }
    pub const fn to(self) -> Square {
        ((self.0 >> 6) & 63) as u8
    }
    pub(crate) const fn flag(self) -> u8 {
        (self.0 >> 12) as u8
    }
    pub const fn promoted(self) -> Option<u8> {
        match self.flag() {
            PROM_N => Some(KNIGHT),
            PROM_B => Some(BISHOP),
            PROM_R => Some(ROOK),
            PROM_Q => Some(QUEEN),
            _ => None,
        }
    }
}

impl std::fmt::Display for Move {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let f = self.from();
        let t = self.to();
        write!(
            out,
            "{}{}{}{}",
            char::from(b'a' + f % 8),
            char::from(b'1' + f / 8),
            char::from(b'a' + t % 8),
            char::from(b'1' + t / 8)
        )?;
        if let Some(k) = self.promoted() {
            write!(
                out,
                "{}",
                match k {
                    KNIGHT => 'n',
                    BISHOP => 'b',
                    ROOK => 'r',
                    QUEEN => 'q',
                    _ => unreachable!(),
                }
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod stage1_tests;

#[cfg(test)]
mod stage2_tests;
