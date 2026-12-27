//! A small, original, deterministic evaluator in centipawns. Placement is
//! relative to the owning color. No networks, runtime allocation or tuning data.
use crate::{color, kind, Position, BISHOP, BLACK, EMPTY, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE};

const MATERIAL: [i32; 7] = [0, 100, 320, 330, 500, 900, 0];

// Construct the two piece-square tables at compile time instead of encoding
// mirrored white/black constants by hand. Index a1..h8 from White's view.
const fn tables(endgame: bool) -> [[i32; 64]; 7] {
    let mut out = [[0; 64]; 7];
    let mut s = 0;
    while s < 64 {
        let f = (s % 8) as i32;
        let r = (s / 8) as i32;
        let fc = if f < 4 { f } else { 7 - f };
        let rc = if r < 4 { r } else { 7 - r };
        let center = fc + rc;
        out[PAWN as usize][s] = fc * 3 + r * r * if endgame { 2 } else { 1 };
        out[KNIGHT as usize][s] = 7 * center - 22;
        out[BISHOP as usize][s] = 4 * center - if r == 0 { 8 } else { 0 };
        out[ROOK as usize][s] = 2 * fc + if r == 6 { 16 } else { 0 };
        out[QUEEN as usize][s] = 2 * center;
        out[KING as usize][s] = if endgame {
            8 * center
        } else {
            -4 * r - 3 * fc + if r == 0 && (f == 2 || f == 6) { 15 } else { 0 }
        };
        s += 1;
    }
    out
}

const MG: [[i32; 64]; 7] = tables(false);
const EG: [[i32; 64]; 7] = tables(true);
const PHASE: [i32; 7] = [0, 0, 1, 1, 2, 4, 0];

/// Positive favors the side to move. This is a static position score, *not*
/// a checkmate, repetition, rule-50 or stalemate test (search handles those).
pub fn evaluate(p: &Position) -> i32 {
    if p.acc.enabled {
        return p.nnue_score();
    }
    let (mut middle, mut ending, mut phase) = (0, 0, 0);
    for (sq, &v) in p.squares.iter().enumerate() {
        if v == EMPTY {
            continue;
        }
        let k = kind(v) as usize;
        let (s, sign) = if color(v) == WHITE {
            (sq, 1)
        } else {
            (sq ^ 56, -1)
        };
        middle += sign * (MATERIAL[k] + MG[k][s]);
        ending += sign * (MATERIAL[k] + EG[k][s]);
        phase += PHASE[k];
    }
    // Promotions can create more material than the usual starting complement.
    let mg = phase.min(24);
    let score = (middle * mg + ending * (24 - mg)) / 24;
    if p.side == BLACK {
        -score
    } else {
        score
    }
}

/// Common guaranteed dead material configurations, not a tablebase or a
/// claim that any position where mate cannot be forced is dead. In particular
/// KNN-K and opposite-colored bishops can participate in a legal mating position.
pub fn is_material_draw(p: &Position) -> bool {
    let [w, b] = &p.bb;
    if [PAWN, ROOK, QUEEN]
        .iter()
        .any(|&k| (w[k as usize] | b[k as usize]) != 0)
    {
        return false;
    }
    let bishops = w[BISHOP as usize] | b[BISHOP as usize];
    let knights = w[KNIGHT as usize] | b[KNIGHT as usize];
    if (bishops | knights).count_ones() <= 1 {
        return true;
    }
    const DARK: u64 = 0xaa55_aa55_aa55_aa55;
    knights == 0 && (bishops & DARK == 0 || bishops & !DARK == 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn p(fen: &str) -> Position {
        Position::from_fen(fen).unwrap()
    }
    #[test]
    fn perspective_color_flip_material_and_placement() {
        let a = p("4k3/8/8/8/3N4/8/8/4K3 w - - 0 1");
        let b = p("4k3/8/8/8/3N4/8/8/4K3 b - - 0 1");
        let opposite = p("4k3/8/8/3n4/8/8/8/4K3 b - - 0 1");
        let rim = p("4k3/8/8/8/N7/8/8/4K3 w - - 0 1");
        assert!(evaluate(&a) >= 300 && evaluate(&a) > evaluate(&rim));
        assert_eq!(evaluate(&a), -evaluate(&b));
        assert_eq!(evaluate(&a), evaluate(&opposite));
        assert_eq!(evaluate(&p(crate::START)), 0);
    }
}
