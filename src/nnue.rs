//! Original compact efficiently updatable neural evaluator (experimental).
//! Two shared perspective accumulators, four own-king buckets, 32 hidden
//! units, squared clipped activations and integer tapered outputs.
use cozy_chess::{BitBoard, Board, Color, Move, Piece, Square};
use std::sync::OnceLock;

pub const HIDDEN: usize = 32;
pub const BASE: usize = 12 * 64;
pub const BUCKETS: usize = 4;
const INPUTS: usize = BUCKETS * BASE;
const QA: i64 = 256;
const QO: i64 = 256;
const CPS: i64 = 400;
const MATERIAL_MG: [i32; 6] = [100, 326, 344, 514, 990, 0];
const MATERIAL_EG: [i32; 6] = [122, 310, 344, 540, 938, 0];
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];

struct Net {
    bias: [i16; HIDDEN],
    embed: Vec<i16>,
    linear: Option<Vec<i16>>,
    mg: [i16; HIDDEN],
    eg: [i16; HIDDEN],
    tempo: i16,
}
impl Net {
    fn load() -> Self {
        let bytes = include_bytes!("nnue-model.bin");
        let version = if &bytes[..8] == b"MEPONN01" {
            1
        } else if &bytes[..8] == b"MEPONN02" {
            2
        } else {
            panic!("unrecognized model format")
        };
        let linear_count = if version == 2 { INPUTS * 2 } else { 0 };
        assert_eq!(
            bytes.len(),
            16 + 2 * (HIDDEN + INPUTS * HIDDEN + linear_count + 2 * HIDDEN + 1)
        );
        let mut words = bytes[8..]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]));
        assert_eq!(words.next(), Some(BUCKETS as i16));
        assert_eq!(words.next(), Some(BASE as i16));
        assert_eq!(words.next(), Some(HIDDEN as i16));
        assert_eq!(words.next(), Some(version));
        let bias: [i16; HIDDEN] = std::array::from_fn(|_| words.next().unwrap());
        let embed: Vec<i16> = words.by_ref().take(INPUTS * HIDDEN).collect();
        let linear = if version == 2 {
            Some(words.by_ref().take(linear_count).collect())
        } else {
            None
        };
        let mg = std::array::from_fn(|_| words.next().unwrap());
        let eg = std::array::from_fn(|_| words.next().unwrap());
        let tempo = words.next().unwrap();
        assert!(words.next().is_none());
        // Verify the worst-case quantized accumulator cannot overflow even
        // during a multi-square transition on a board with all squares occupied.
        let biggest = embed.iter().map(|&v| i32::from(v).abs()).max().unwrap();
        let bias_max = bias.iter().map(|&v| i32::from(v).abs()).max().unwrap();
        assert!(biggest * 70 + bias_max <= i32::from(i16::MAX));
        Self {
            bias,
            embed,
            linear,
            mg,
            eg,
            tempo,
        }
    }
    #[inline]
    fn add(&self, view: &mut [i16; HIDDEN], linear: &mut [i32; 2], idx: usize, sign: i32) {
        let start = idx * HIDDEN;
        let weights = &self.embed[start..start + HIDDEN];
        if sign > 0 {
            for (acc, &weight) in view.iter_mut().zip(weights) {
                *acc += weight;
            }
        } else {
            for (acc, &weight) in view.iter_mut().zip(weights) {
                *acc -= weight;
            }
        }
        if let Some(skip) = &self.linear {
            linear[0] += sign * i32::from(skip[idx * 2]);
            linear[1] += sign * i32::from(skip[idx * 2 + 1]);
        }
    }
}
fn net() -> &'static Net {
    static NET: OnceLock<Net> = OnceLock::new();
    NET.get_or_init(Net::load)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Transform {
    bucket: usize,
    xor: usize,
}
impl Transform {
    fn new(b: &Board, side: Color) -> Self {
        let rank_flip = if side == Color::Black { 56 } else { 0 };
        let relative = (b.king(side) as usize) ^ rank_flip;
        let file_flip = if relative % 8 >= 4 { 7 } else { 0 };
        let canonical = relative ^ file_flip;
        let bucket = 2 * usize::from(canonical / 8 >= 2) + usize::from(canonical % 8 >= 2);
        Self {
            bucket,
            xor: rank_flip ^ file_flip,
        }
    }
    #[inline]
    fn feature(self, side: Color, color: Color, piece: Piece, sq: Square) -> usize {
        self.bucket * BASE
            + (usize::from(color != side) * 6 + piece as usize) * 64
            + ((sq as usize) ^ self.xor)
    }
}

/// An accumulator contains only position-dependent state. No draw/clock
/// context or side-to-move specific values are cached in its hidden vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accumulator {
    views: [[i16; HIDDEN]; 2],
    linear: [[i32; 2]; 2],
    transforms: [Transform; 2],
    material: [i32; 2],
    phase: i32,
}
impl Accumulator {
    fn rebuild_view(b: &Board, side: Color, t: Transform, n: &Net) -> ([i16; HIDDEN], [i32; 2]) {
        let mut view = n.bias;
        let mut linear = [0; 2];
        for color in [Color::White, Color::Black] {
            for piece in Piece::ALL {
                for sq in b.colored_pieces(color, piece) {
                    n.add(&mut view, &mut linear, t.feature(side, color, piece, sq), 1);
                }
            }
        }
        (view, linear)
    }
    pub fn from_board(b: &Board) -> Self {
        let n = net();
        let transforms = [
            Transform::new(b, Color::White),
            Transform::new(b, Color::Black),
        ];
        let (w, wl) = Self::rebuild_view(b, Color::White, transforms[0], n);
        let (bl, bll) = Self::rebuild_view(b, Color::Black, transforms[1], n);
        let mut out = Self {
            views: [w, bl],
            linear: [wl, bll],
            transforms,
            material: [0; 2],
            phase: 0,
        };
        for color in [Color::White, Color::Black] {
            let sign = if color == Color::White { 1 } else { -1 };
            for piece in Piece::ALL {
                let count = b.colored_pieces(color, piece).len() as i32;
                let i = piece as usize;
                out.material[0] += count * sign * MATERIAL_MG[i];
                out.material[1] += count * sign * MATERIAL_EG[i];
                out.phase += count * PHASE[i];
            }
        }
        out
    }
    /// Incremental updates compare legal before/after boards. Changed color
    /// and piece bitboards cover EP, promotion, capture and both castle moves;
    /// no special handling of internal castling notation is needed.
    pub fn after(&self, before: &Board, after: &Board) -> Self {
        let mut changed = BitBoard::EMPTY;
        for color in [Color::White, Color::Black] {
            changed |= before.colors(color) ^ after.colors(color);
        }
        for piece in Piece::ALL {
            changed |= before.pieces(piece) ^ after.pieces(piece);
        }
        self.after_changed(before, after, changed)
    }
    /// Fast path when the validated standard-chess move is available.
    pub fn after_move(&self, before: &Board, after: &Board, m: Move) -> Self {
        let side = before.side_to_move();
        let mut changed = m.from.bitboard() | m.to.bitboard();
        if before.piece_on(m.from) == Some(Piece::King) && before.colors(side).has(m.to) {
            // cozy-chess encodes castling as king-to-own-rook.
            // Include its actual king/rook destinations.
            changed |= after.king(side).bitboard();
            let rook_file = if m.to.file() > m.from.file() {
                cozy_chess::File::F
            } else {
                cozy_chess::File::D
            };
            changed |= Square::new(rook_file, m.from.rank()).bitboard();
        } else if before.piece_on(m.from) == Some(Piece::Pawn)
            && m.from.file() != m.to.file()
            && before.piece_on(m.to).is_none()
        {
            changed |= Square::new(m.to.file(), m.from.rank()).bitboard();
        }
        self.after_changed(before, after, changed)
    }
    fn after_changed(&self, before: &Board, after: &Board, changed: BitBoard) -> Self {
        let n = net();
        if changed.is_empty() {
            return *self;
        } // Includes a hypothetical pass.
        let mut out = *self;
        let new = [
            Transform::new(after, Color::White),
            Transform::new(after, Color::Black),
        ];
        let rebuild = [new[0] != self.transforms[0], new[1] != self.transforms[1]];
        for side in [Color::White, Color::Black] {
            if rebuild[side as usize] {
                let (v, l) = Self::rebuild_view(after, side, new[side as usize], n);
                out.views[side as usize] = v;
                out.linear[side as usize] = l;
            }
        }
        for sq in changed {
            for (b, delta) in [(before, -1), (after, 1)] {
                if let (Some(piece), Some(color)) = (b.piece_on(sq), b.color_on(sq)) {
                    let signed = delta * if color == Color::White { 1 } else { -1 };
                    let i = piece as usize;
                    out.material[0] += signed * MATERIAL_MG[i];
                    out.material[1] += signed * MATERIAL_EG[i];
                    out.phase += delta * PHASE[i];
                    for side in [Color::White, Color::Black] {
                        let si = side as usize;
                        if !rebuild[si] {
                            n.add(
                                &mut out.views[si],
                                &mut out.linear[si],
                                new[si].feature(side, color, piece, sq),
                                delta,
                            );
                        }
                    }
                }
            }
        }
        out.transforms = new;
        out
    }
    /// Deterministic, integer-only inference in White centipawns.
    pub fn white_score(&self, side: Color) -> i32 {
        let n = net();
        let (mut mg, mut eg) = (0i64, 0i64);
        for i in 0..HIDDEN {
            let w = i64::from(self.views[0][i]).clamp(0, QA);
            let b = i64::from(self.views[1][i]).clamp(0, QA);
            let d = w * w - b * b;
            mg += d * i64::from(n.mg[i]);
            eg += d * i64::from(n.eg[i]);
        }
        let p = i64::from(self.phase.clamp(0, 24));
        let residual = ((mg * p + eg * (24 - p)) * CPS / (QA * QA * QO * 24)) as i32;
        let material = ((i64::from(self.material[0]) * p + i64::from(self.material[1]) * (24 - p))
            / 24) as i32;
        let linear = (i64::from(self.linear[0][0] - self.linear[1][0]) * p
            + i64::from(self.linear[0][1] - self.linear[1][1]) * (24 - p))
            / 24;
        (material
            + linear as i32
            + residual
            + i32::from(n.tempo) * if side == Color::White { 1 } else { -1 })
        .clamp(-24000, 24000)
    }
    pub fn score(&self, b: &Board) -> i32 {
        let white = self.white_score(b.side_to_move());
        if b.side_to_move() == Color::White {
            white
        } else {
            -white
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game;

    fn check(fen: &str, mov: &str) {
        let b = game::position(&format!("fen {fen}")).unwrap().0;
        let a = Accumulator::from_board(&b);
        let m = game::parse_move(&b, mov).unwrap();
        let next = game::after(&b, m);
        let incremental = a.after_move(&b, &next, m);
        assert_eq!(incremental, a.after(&b, &next));
        assert_eq!(incremental, Accumulator::from_board(&next));
        assert_eq!(
            incremental.score(&next),
            Accumulator::from_board(&next).score(&next)
        );
    }
    #[test]
    fn all_special_move_deltas_match_refresh() {
        check("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1");
        check("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8");
        check("k7/8/8/5pPK/8/8/8/8 w - f6 0 1", "g5f6");
        check("7k/P7/8/8/8/8/8/7K w - - 0 1", "a7a8q");
        check("7k/P7/8/8/8/8/8/7K w - - 0 1", "a7a8n");
        check("r6k/1P6/8/8/8/8/8/7K w - - 0 1", "b7a8r");
        check("7k/8/8/8/3q4/8/3R4/7K w - - 0 1", "d2d4");
    }
    #[test]
    fn thousands_of_incremental_transitions_match_refresh() {
        let mut rng = 8412u64;
        for _ in 0..32 {
            let mut b = Board::default();
            let mut a = Accumulator::from_board(&b);
            for _ in 0..96 {
                let moves = game::legal_moves(&b);
                if moves.is_empty() {
                    break;
                }
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let m = moves[((rng >> 32) as usize) % moves.len()];
                let next = game::after(&b, m);
                a = a.after_move(&b, &next, m);
                assert_eq!(a, Accumulator::from_board(&next));
                if let Some(pass) = next.null_move() {
                    assert_eq!(a.after(&next, &pass), Accumulator::from_board(&pass));
                }
                b = next;
            }
        }
    }
    #[test]
    fn quantized_export_matches_python_parity_fixture() {
        for line in include_str!("../tests/nnue-parity.tsv").lines() {
            let (fen, cp) = line.split_once('\t').unwrap();
            let b = Board::from_fen(fen, false).unwrap();
            let expected = cp.parse::<i32>().unwrap();
            assert_eq!(
                Accumulator::from_board(&b).white_score(b.side_to_move()),
                expected,
                "{fen}"
            );
        }
    }
    #[test]
    fn exact_color_symmetry() {
        let a = Board::from_fen("8/3k4/2p5/8/4P3/3K4/2R5/8 w - - 0 1", false).unwrap();
        let b = Board::from_fen("8/2r5/3k4/4p3/8/2P5/3K4/8 b - - 0 1", false).unwrap();
        assert_eq!(
            Accumulator::from_board(&a).score(&a),
            Accumulator::from_board(&b).score(&b)
        );
        assert_eq!(
            Accumulator::from_board(&a).white_score(a.side_to_move()),
            -Accumulator::from_board(&b).white_score(b.side_to_move())
        );
    }
}
