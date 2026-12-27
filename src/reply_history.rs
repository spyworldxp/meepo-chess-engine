//! Small, search-local map of quiet replies to the opponent's last move.
//! Each previous-move class owns a four-cell heavy-hitter list. We do not
//! reserve a dense table, share state between games, or change evaluation.
use cozy_chess::{Board, File, Move, Piece, Square};

const CLASSES: usize = 6 * 64;
const SLOTS: usize = 4;

#[derive(Clone, Copy, Default)]
struct Cell {
    reply: u16,
    weight: u16,
}

pub(super) struct Replies {
    rows: Box<[[Cell; SLOTS]]>,
}

pub(super) fn class(board: &Board, m: Move) -> u16 {
    let piece = m
        .promotion
        .unwrap_or_else(|| board.piece_on(m.from).unwrap());
    // cozy-chess represents castling internally as king captures own rook;
    // label the actual landing square, not the rook's starting square.
    let to = if piece == Piece::King && board.colors(board.side_to_move()).has(m.to) {
        let file = if m.to.file() > m.from.file() {
            File::G
        } else {
            File::C
        };
        Square::new(file, m.from.rank())
    } else {
        m.to
    };
    (piece as usize * 64 + to as usize) as u16
}

impl Replies {
    pub(super) fn new() -> Self {
        Self {
            rows: vec![[Cell::default(); SLOTS]; 2 * CLASSES].into_boxed_slice(),
        }
    }
    fn row(side: usize, prev: u16) -> usize {
        side * CLASSES + prev as usize
    }
    pub(super) fn score(&self, side: usize, prev: u16, reply: u16) -> i32 {
        self.rows[Self::row(side, prev)]
            .iter()
            .find(|c| c.weight != 0 && c.reply == reply)
            .map_or(0, |c| c.weight as i32)
    }
    pub(super) fn credit(&mut self, side: usize, prev: u16, reply: u16, d: i32) {
        let row = &mut self.rows[Self::row(side, prev)];
        let gain = (16 * d * d).clamp(16, 512) as u16;
        let found = row.iter().position(|c| c.weight > 0 && c.reply == reply);
        // A cutoff for one move is evidence against stale replies in that
        // same context only. Bounded decay permits another response to replace
        // the weakest member without tracking all 384 reply classes.
        for (i, c) in row.iter_mut().enumerate() {
            if Some(i) != found {
                c.weight = c.weight.saturating_sub(gain / 4);
            }
        }
        if let Some(i) = found {
            row[i].weight = (row[i].weight + gain).min(4096);
        } else {
            let i = row
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| c.weight)
                .unwrap()
                .0;
            if row[i].weight < gain {
                row[i] = Cell {
                    reply,
                    weight: gain,
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game;
    #[test]
    fn rewards_are_scoped_bounded_and_decay() {
        let mut r = Replies::new();
        assert_eq!(r.score(0, 22, 0), 0);
        r.credit(0, 22, 0, 2);
        assert_eq!(r.score(0, 22, 0), 64);
        assert_eq!(r.score(1, 22, 0), 0);
        assert_eq!(r.score(0, 23, 0), 0);
        r.credit(0, 22, 25, 2);
        assert_eq!(r.score(0, 22, 0), 48);
        for _ in 0..200 {
            r.credit(0, 22, 25, 20);
        }
        assert_eq!(r.score(0, 22, 0), 0);
        assert_eq!(r.score(0, 22, 25), 4096);
        assert_eq!(std::mem::size_of::<Cell>() * SLOTS * 2 * CLASSES, 12288);
    }
    #[test]
    fn actual_landing_squares_and_promoted_piece() {
        for (fen, text, sq, pc) in [
            (
                "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                "e1g1",
                Square::G1,
                Piece::King,
            ),
            (
                "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
                "e8c8",
                Square::C8,
                Piece::King,
            ),
            (
                "8/P6k/8/8/8/8/8/4K3 w - - 0 1",
                "a7a8q",
                Square::A8,
                Piece::Queen,
            ),
        ] {
            let b = Board::from_fen(fen, false).unwrap();
            assert_eq!(
                class(&b, game::parse_move(&b, text).unwrap()) as usize,
                pc as usize * 64 + sq as usize
            );
        }
    }
}
