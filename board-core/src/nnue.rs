//! Stage 5: original, embedded, quantized network. All widths and scales are
//! fixed by the on-disk contract; no per-position or search-time allocation.
use crate::{color, kind, piece, Move, Position, CASTLE, EMPTY, EN_PASSANT, KING, ROOK};

const H: usize = 32;
const INPUT: usize = 4 * 12 * 64;
// Alternate original networks are opt-in research builds. The normal weights
// and Stage 6 classical UCI default are unchanged.
#[cfg(all(feature = "v24-stockfish-only", feature = "v24-ensemble"))]
compile_error!("Choose only one V24 evaluator feature");
type Weights = [u8; 8 + (INPUT * H + H + 2 * H) * 2 + 4];
#[cfg(not(any(feature = "v24-stockfish-only", feature = "v24-ensemble")))]
const BYTES: &Weights = include_bytes!("../networks/meepo-s5.nnue");
#[cfg(feature = "v24-ensemble")]
const BYTES: &Weights = include_bytes!("../networks/meepo-v24-ensemble.nnue");
#[cfg(all(feature = "v24-stockfish-only", not(feature = "v24-ensemble")))]
const BYTES: &Weights = include_bytes!("../networks/meepo-v24-stockfish-only.nnue");

struct Network {
    rows: [[i16; H]; INPUT],
    bias: [i16; H],
    head: [i16; 2 * H],
    offset: i32,
}
const fn i16at(i: usize) -> i16 {
    i16::from_le_bytes([BYTES[i], BYTES[i + 1]])
}
const fn network() -> Network {
    let mut n = Network {
        rows: [[0; H]; INPUT],
        bias: [0; H],
        head: [0; 2 * H],
        offset: 0,
    };
    let mut i = 0;
    while i < 8 {
        assert!(BYTES[i] == b"MEEPNN01"[i]);
        i += 1;
    }
    let mut at = 8;
    i = 0;
    while i < INPUT {
        let mut j = 0;
        while j < H {
            n.rows[i][j] = i16at(at);
            at += 2;
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < H {
        n.bias[i] = i16at(at);
        at += 2;
        i += 1;
    }
    i = 0;
    while i < 2 * H {
        n.head[i] = i16at(at);
        at += 2;
        i += 1;
    }
    n.offset = i32::from_le_bytes([BYTES[at], BYTES[at + 1], BYTES[at + 2], BYTES[at + 3]]);
    n
}
static NET: Network = network();

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Acc {
    pub(crate) enabled: bool,
    lanes: [[i32; H]; 2],
}

#[inline]
fn bucket(side: u8, sq: u8) -> usize {
    let s = sq ^ (side * 56);
    usize::from((s >> 5) * 2 + ((s & 7) >> 2))
}

#[inline]
fn row(view: u8, k: usize, p: u8, sq: u8) -> &'static [i16; H] {
    &NET.rows[(k * 12 + usize::from((color(p) ^ view) * 6 + kind(p) - 1)) * 64
        + usize::from(sq ^ (view * 56))]
}

#[inline]
fn add(lane: &mut [i32; H], v: &[i16; H], sign: i32) {
    // Fixed, contiguous loops allow LLVM to vectorize on the chosen CPU.
    for (a, &b) in lane.iter_mut().zip(v) {
        *a += i32::from(b) * sign;
    }
}
fn refresh(p: &Position, view: u8, k: usize) -> [i32; H] {
    let mut lane = NET.bias.map(i32::from);
    let mut occupied = p.occ[0] | p.occ[1];
    while occupied != 0 {
        let sq = occupied.trailing_zeros() as u8;
        occupied &= occupied - 1;
        add(&mut lane, row(view, k, p.squares[sq as usize], sq), 1);
    }
    lane
}
fn king_bucket(p: &Position, view: u8) -> usize {
    bucket(
        view,
        p.bb[view as usize][KING as usize].trailing_zeros() as u8,
    )
}
impl Position {
    /// The legacy Stage 2-4 binaries/library positions start classical. Stage 5
    /// selects the bundled model at its boundary, before searching the root.
    pub fn set_nnue(&mut self, enabled: bool) {
        if self.acc.enabled == enabled {
            return;
        }
        self.acc = if enabled {
            Acc {
                enabled: true,
                lanes: std::array::from_fn(|i| refresh(self, i as u8, king_bucket(self, i as u8))),
            }
        } else {
            Acc::default()
        };
    }
    pub(crate) fn update_acc<const UNDO: bool>(&mut self, m: Move, mover: u8, captured: u8) {
        if !self.acc.enabled {
            return;
        }
        let us = color(mover);
        let from = m.from();
        let to = m.to();
        let capture_sq = if m.flag() == EN_PASSANT { to ^ 8 } else { to };
        let promoted = m.promoted().map_or(mover, |k| piece(us, k));
        let direction = if UNDO { -1 } else { 1 };
        for view in 0..2u8 {
            let k = king_bucket(self, view);
            // Each view is anchored ONLY to its own king. If the anchored
            // king crossed a bucket, refresh only that view on the final board.
            if kind(mover) == KING && us == view && bucket(view, from) != bucket(view, to) {
                self.acc.lanes[view as usize] = refresh(self, view, k);
                continue;
            }
            let a = &mut self.acc.lanes[view as usize];
            add(a, row(view, k, mover, from), -direction);
            add(a, row(view, k, promoted, to), direction);
            if captured != EMPTY {
                add(a, row(view, k, captured, capture_sq), -direction);
            }
            if m.flag() == CASTLE {
                let (rf, rt) = crate::position::castle_rook(to);
                let rook = piece(us, ROOK);
                add(a, row(view, k, rook, rf), -direction);
                add(a, row(view, k, rook, rt), direction);
            }
        }
    }
    #[inline]
    pub(crate) fn nnue_score(&self) -> i32 {
        let stm = self.side as usize;
        // Any i16 head and any i32 bias are valid in the wire format.
        let mut y = i64::from(NET.offset);
        for i in 0..H {
            y += i64::from(self.acc.lanes[stm][i].clamp(0, 127)) * i64::from(NET.head[i]);
            y += i64::from(self.acc.lanes[stm ^ 1][i].clamp(0, 127)) * i64::from(NET.head[i + H]);
        }
        // A static value must never masquerade as a mate score.
        (y / 64).clamp(-20_000, 20_000) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{evaluate, START};

    fn check(p: &Position) {
        let mut fresh = p.clone();
        fresh.set_nnue(false);
        fresh.set_nnue(true);
        assert_eq!(p.acc, fresh.acc);
        assert_eq!(evaluate(p), evaluate(&fresh));
        assert_eq!(p.key(), p.compute_key());
    }

    #[test]
    fn explicit_special_move_deltas_and_inverse() {
        for (fen, moves) in [
            (START, "e2e4 g1f3"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1 e1c1 a1a8"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8 e8c8 h8h1"),
            ("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1", "e5d6"),
            ("7k/8/8/8/3Pp3/8/8/K7 b - d3 0 1", "e4d3"),
            (
                "2r4k/1P6/8/8/8/8/8/K7 w - - 0 1",
                "b7c8n b7c8b b7c8r b7c8q b7b8n b7b8b b7b8r b7b8q",
            ),
            ("7k/8/8/8/3K4/8/8/8 w - - 0 1", "d4e4 d4d5 d4e5 d4c3"),
        ] {
            let mut p = Position::from_fen(fen).unwrap();
            p.set_nnue(true);
            check(&p);
            for text in moves.split_whitespace() {
                let m = p
                    .legal_moves()
                    .as_slice()
                    .iter()
                    .find(|m| m.to_string() == text)
                    .copied()
                    .unwrap();
                let root = p.clone();
                let u = p.make(m);
                check(&p);
                p.unmake(m, u);
                check(&p);
                assert_eq!(p, root);
            }
        }
    }
    #[test]
    fn randomized_trajectories_rewind_and_null() {
        let mut seed = 0x67df3457abed22u64;
        let mut edges = 0;
        let mut passes = 0;
        for _ in 0..48 {
            let mut p = Position::from_fen(START).unwrap();
            p.set_nnue(true);
            let root = p.clone();
            let mut hist = Vec::new(); // Test oracle only.
            for _ in 0..80 {
                check(&p);
                if !p.in_check(p.side) {
                    let q = p.after_null();
                    check(&q);
                    assert_eq!(q.acc, p.acc);
                    assert_eq!(q.side, p.side ^ 1);
                    passes += 1;
                }
                let ms = p.legal_moves();
                if ms.as_slice().is_empty() {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let m = ms.as_slice()[seed as usize % ms.as_slice().len()];
                hist.push((m, p.make(m)));
                edges += 1;
            }
            check(&p);
            while let Some((m, u)) = hist.pop() {
                p.unmake(m, u);
                check(&p);
            }
            assert_eq!(p, root);
        }
        assert!(edges > 3000 && passes > 2000);
        println!("random legal edges and inverse: {edges}; null passes: {passes}");
    }
}

#[cfg(test)]
mod export_parity {
    use crate::{evaluate, Position};
    #[test]
    fn frozen_python_integer_reference_is_bit_exact() {
        let mut count = 0;
        #[cfg(not(any(feature = "v24-stockfish-only", feature = "v24-ensemble")))]
        let fixture = include_str!("../training/parity.tsv");
        #[cfg(feature = "v24-ensemble")]
        let fixture = include_str!("../experiments/v24/artifacts/ensemble-parity.tsv");
        #[cfg(all(feature = "v24-stockfish-only", not(feature = "v24-ensemble")))]
        let fixture = include_str!("../experiments/v24/artifacts/sf-only-parity.tsv");
        for row in fixture.lines() {
            let (fen, answer) = row.rsplit_once('\t').unwrap();
            let mut p = Position::from_fen(fen).unwrap();
            p.set_nnue(true);
            assert_eq!(evaluate(&p), answer.parse::<i32>().unwrap(), "{fen}");
            count += 1;
        }
        assert_eq!(count, 16);
    }
}
