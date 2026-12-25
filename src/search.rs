//! Single-worker iterative deepening. A separate reader can stop the worker at
//! any node; interrupted iterations never replace the last completed result.
use crate::{eval::ORDER_VALUE, game};
use cozy_chess::{Board, Move, Piece};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

pub const MATE: i32 = 30000;
pub const MATE_RANGE: i32 = MATE - 200;
const INF: i32 = 31000;
const MAX: usize = 128;
#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    context: u64,
    best: Option<Move>,
    score: i16,
    depth: u8,
    bound: u8,
}

#[derive(Clone, Copy, Default)]
struct EvalEntry {
    key: u64,
    score: i16,
    valid: bool,
}
pub struct Table {
    slots: Vec<Entry>,
    // Exact reciprocal for the same arbitrary-length modulo table. Retains
    // the configured memory budget, slot identity and collision behavior.
    #[cfg(target_pointer_width = "64")]
    slot_reciprocal: u64,
    evaluations: Vec<EvalEntry>,
    #[cfg(all(
        not(feature = "gpu-backbone"),
        feature = "pretrained",
        not(any(feature = "nnue", feature = "fitted"))
    ))]
    net: crate::pretrained::Cache,
    #[cfg(feature = "gpu-backbone")]
    net: crate::gpu_body::Cache,
    #[cfg(feature = "gpu-hybrid")]
    anchor: crate::pretrained::Cache,
}
impl Table {
    pub fn new(mb: usize) -> Self {
        let bytes = mb.clamp(1, 256) * 1024 * 1024;
        // Partition the existing Hash memory budget; don't silently allocate
        // extra transposition-like storage outside the configured limit.
        let cache_count = (bytes / 8 / std::mem::size_of::<EvalEntry>())
            .max(1)
            .next_power_of_two();
        let count = ((bytes - cache_count * std::mem::size_of::<EvalEntry>())
            / std::mem::size_of::<Entry>())
        .max(1);
        Self {
            #[cfg(all(
                not(feature = "gpu-backbone"),
                feature = "pretrained",
                not(any(feature = "nnue", feature = "fitted"))
            ))]
            net: crate::pretrained::Cache::default(),
            #[cfg(feature = "gpu-backbone")]
            net: crate::gpu_body::Cache::default(),
            #[cfg(feature = "gpu-hybrid")]
            anchor: crate::pretrained::Cache::default(),
            slots: vec![Entry::default(); count],
            #[cfg(target_pointer_width = "64")]
            slot_reciprocal: ((1u128 << 64) / count as u128) as u64,
            evaluations: vec![EvalEntry::default(); cache_count],
        }
    }
    pub fn clear(&mut self) {
        self.slots.fill(Entry::default());
        self.evaluations.fill(EvalEntry::default());
    }
    #[cfg(any(not(feature = "nnue"), feature = "gpu-backbone", test))]
    fn static_eval(&mut self, b: &Board) -> i32 {
        #[cfg(any(
            feature = "gpu-backbone",
            all(feature = "pretrained", not(any(feature = "nnue", feature = "fitted")))
        ))]
        {
            let key = b.hash();
            let idx = key as usize & (self.evaluations.len() - 1);
            let e = self.evaluations[idx];
            if e.valid && e.key == key {
                return i32::from(e.score);
            }
            let score = crate::eval::conversion(b).unwrap_or_else(|| {
                let v = self.net.score(b);
                #[cfg(feature = "gpu-hybrid")]
                {
                    crate::eval::blend_gpu(self.anchor.score(b), v)
                }
                #[cfg(not(feature = "gpu-hybrid"))]
                v
            });
            self.evaluations[idx] = EvalEntry {
                key,
                score: score as i16,
                valid: true,
            };
            score
        }
        #[cfg(not(any(
            feature = "gpu-backbone",
            all(feature = "pretrained", not(any(feature = "nnue", feature = "fitted")))
        )))]
        self.cached_eval(b, || crate::eval::evaluate(b))
    }
    #[cfg(not(any(
        feature = "gpu-backbone",
        all(feature = "pretrained", not(any(feature = "nnue", feature = "fitted")))
    )))]
    fn cached_eval(&mut self, b: &Board, compute: impl FnOnce() -> i32) -> i32 {
        let key = b.hash();
        let index = key as usize & (self.evaluations.len() - 1);
        let entry = self.evaluations[index];
        if entry.valid && entry.key == key {
            return i32::from(entry.score);
        }
        let score = compute();
        self.evaluations[index] = EvalEntry {
            key,
            score: score as i16,
            valid: true,
        };
        score
    }
    #[inline(always)]
    fn slot_index(&self, k: u64) -> usize {
        #[cfg(target_pointer_width = "64")]
        {
            let n = self.slots.len() as u64;
            // floor(2^64/n) underestimates quotient by at most one
            // for k < 2^64. The product quotient*n is <= k.
            let quotient = ((k as u128 * self.slot_reciprocal as u128) >> 64) as u64;
            let remainder = k - quotient * n;
            (if remainder >= n {
                remainder - n
            } else {
                remainder
            }) as usize
        }
        #[cfg(not(target_pointer_width = "64"))]
        {
            (k as usize) % self.slots.len()
        }
    }
    fn get(&self, k: u64) -> Option<Entry> {
        let e = self.slots[self.slot_index(k)];
        (e.bound != 0 && e.key == k).then_some(e)
    }
    fn put(&mut self, e: Entry) {
        let i = self.slot_index(e.key);
        let old = self.slots[i];
        if old.key != e.key || old.context != e.context || old.depth <= e.depth || e.bound == 1 {
            self.slots[i] = e;
        }
    }
}
#[derive(Clone, Copy)]
pub struct Limits {
    pub depth: u8,
    pub nodes: u64,
    pub time: Option<Duration>,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            depth: 96,
            nodes: u64::MAX,
            time: None,
        }
    }
}
#[derive(Clone, Debug)]
pub struct ResultLine {
    pub depth: u8,
    pub score: i32,
    pub nodes: u64,
    pub elapsed: Duration,
    pub pv: Vec<Move>,
}
pub fn uci_score(score: i32) -> String {
    if score.abs() >= MATE_RANGE {
        let plies = MATE - score.abs();
        format!("mate {}", score.signum() * ((plies + 1) / 2))
    } else {
        format!("cp {score}")
    }
}
fn packed(s: i32, p: usize) -> i16 {
    (if s >= MATE_RANGE {
        s + p as i32
    } else if s <= -MATE_RANGE {
        s - p as i32
    } else {
        s
    }) as i16
}
fn unpack(s: i16, p: usize) -> i32 {
    let v = s as i32;
    if v >= MATE_RANGE {
        v - p as i32
    } else if v <= -MATE_RANGE {
        v + p as i32
    } else {
        v
    }
}
fn signature(k: u64) -> u64 {
    let a = k ^ (k >> 29);
    a.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(21)
}
fn initial_context(b: &Board, h: &[u64]) -> u64 {
    h.iter()
        .rev()
        .take(b.halfmove_clock() as usize + 1)
        .fold(0u64, |a, &k| a.wrapping_add(signature(k)))
}
fn next_context(parent: u64, b: &Board, k: u64) -> u64 {
    if b.halfmove_clock() == 0 {
        signature(k)
    } else {
        parent.wrapping_add(signature(k))
    }
}
fn tt_context(history: u64, b: &Board) -> u64 {
    history ^ (b.halfmove_clock() as u64).wrapping_mul(0x8ebc6af09c88c6e3)
}

struct Worker<'a> {
    table: &'a mut Table,
    stop: Arc<AtomicBool>,
    begin: Instant,
    limits: Limits,
    nodes: u64,
    history: Vec<u64>,
    killers: [[Option<Move>; 2]; MAX],
    quiet: [[[i32; 64]; 64]; 2],
    in_null: bool,
    #[cfg(all(feature = "nnue", not(feature = "gpu-backbone")))]
    accumulators: [crate::nnue::Accumulator; MAX],
}
impl Worker<'_> {
    fn static_eval(&mut self, b: &Board, _ply: usize) -> i32 {
        #[cfg(all(feature = "nnue", not(feature = "gpu-backbone")))]
        {
            let accumulator = &self.accumulators[_ply];
            self.table.cached_eval(b, || {
                crate::eval::conversion(b).unwrap_or_else(|| accumulator.score(b))
            })
        }
        #[cfg(any(not(feature = "nnue"), feature = "gpu-backbone"))]
        {
            self.table.static_eval(b)
        }
    }
    #[cfg(all(feature = "nnue", not(feature = "gpu-backbone")))]
    fn transition_move(&mut self, b: &Board, n: &Board, m: Move, p: usize) {
        self.accumulators[p + 1] = self.accumulators[p].after_move(b, n, m);
    }
    #[cfg(any(not(feature = "nnue"), feature = "gpu-backbone"))]
    #[inline(always)]
    fn transition_move(&mut self, _b: &Board, _n: &Board, _m: Move, _p: usize) {}
    #[cfg(all(feature = "nnue", not(feature = "gpu-backbone")))]
    fn transition_pass(&mut self, p: usize) {
        self.accumulators[p + 1] = self.accumulators[p];
    }
    #[cfg(any(not(feature = "nnue"), feature = "gpu-backbone"))]
    #[inline(always)]
    fn transition_pass(&mut self, _p: usize) {}
    fn tick(&mut self) -> Option<()> {
        if self.stop.load(Ordering::Relaxed)
            || self.nodes >= self.limits.nodes
            || (self.nodes & 63 == 0 && self.limits.time.is_some_and(|d| self.begin.elapsed() >= d))
        {
            return None;
        }
        self.nodes += 1;
        Some(())
    }
    fn drawn(&self, b: &Board) -> bool {
        game::insufficient(b)
            || (!self.in_null && (b.halfmove_clock() >= 100 || game::repeated(b, &self.history)))
    }
    fn order(&self, b: &Board, m: Move, p: usize, tt: Option<Move>) -> i32 {
        if Some(m) == tt {
            return 1000000;
        }
        let mut val = m.promotion.map_or(0, |pc| 90000 + ORDER_VALUE[pc as usize]);
        if let Some(v) = game::capture(b, m) {
            val += 100000 + 16 * ORDER_VALUE[v as usize]
                - ORDER_VALUE[b.piece_on(m.from).unwrap() as usize] / 8;
        }
        if val != 0 {
            return val;
        }
        if Some(m) == self.killers[p][0] {
            return 80000;
        }
        if Some(m) == self.killers[p][1] {
            return 79000;
        }
        self.quiet[b.side_to_move() as usize][m.from as usize][m.to as usize]
    }
    fn sort(&self, b: &Board, moves: &mut [Move], ply: usize, tt: Option<Move>) {
        if moves.len() < 2 {
            return;
        }
        // Short tactical lists dominate quiescence. Stable insertion sorting
        // caches each move's priority on the stack and preserves tied order.
        if moves.len() <= 48 {
            let mut keys = [0; 48];
            for i in 0..moves.len() {
                let mv = moves[i];
                let value = self.order(b, mv, ply, tt);
                let mut j = i;
                while j > 0 && keys[j - 1] < value {
                    moves[j] = moves[j - 1];
                    keys[j] = keys[j - 1];
                    j -= 1;
                }
                moves[j] = mv;
                keys[j] = value;
            }
        } else {
            moves.sort_by_cached_key(|&m| std::cmp::Reverse(self.order(b, m, ply, tt)));
        }
    }
    fn reward(&mut self, b: &Board, m: Move, ply: usize, depth: i32) {
        if self.killers[ply][0] != Some(m) {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = Some(m);
        }
        let h = &mut self.quiet[b.side_to_move() as usize][m.from as usize][m.to as usize];
        let bonus = (16 * depth * depth).min(2048);
        *h += bonus - *h * bonus / 16000;
    }
    fn q(&mut self, b: &Board, mut alpha: i32, beta: i32, p: usize) -> Option<i32> {
        self.tick()?;
        let check = !b.checkers().is_empty();
        if self.drawn(b) {
            return Some(if check && !game::has_legal(b) {
                -MATE + p as i32
            } else {
                0
            });
        }
        if p >= MAX - 1 {
            return Some(if game::has_legal(b) {
                self.static_eval(b, p)
            } else if check {
                -MATE + p as i32
            } else {
                0
            });
        }
        let stand = if !check {
            let score = self.static_eval(b, p);
            if score >= beta {
                // A stand-pat score cannot override stalemate.
                return Some(if game::has_legal(b) { score } else { 0 });
            }
            alpha = alpha.max(score);
            Some(score)
        } else {
            None
        };
        let captures = b.colors(!b.side_to_move());
        let promotion = cozy_chess::Rank::Eighth
            .relative_to(b.side_to_move())
            .bitboard();
        let ep = b.en_passant().map_or(cozy_chess::BitBoard::EMPTY, |f| {
            cozy_chess::Square::new(f, cozy_chess::Rank::Sixth.relative_to(b.side_to_move()))
                .bitboard()
        });
        let mut moves = Vec::with_capacity(if check { 16 } else { 8 });
        let mut has_legal = false;
        b.generate_moves(|mut group| {
            has_legal |= !group.to.is_empty();
            if !check {
                group.to &= if group.piece == Piece::Pawn {
                    captures | promotion | ep
                } else {
                    captures
                };
            }
            moves.extend(group);
            false
        });
        // The unmasked groups already establish legal existence. The
        // second full generation on a non-cutoff q-node is unnecessary.
        if !has_legal {
            return Some(if check { -MATE + p as i32 } else { 0 });
        }
        self.sort(b, &mut moves, p, None);
        for m in moves {
            let n = game::after(b, m);
            // Delta pruning only in material-rich, non-check quiescence.
            // Leave checking captures, promotions, evasions and endgames intact.
            if let (Some(base), Some(victim)) = (stand, game::capture(b, m)) {
                if m.promotion.is_none()
                    && n.checkers().is_empty()
                    && alpha.abs() < MATE_RANGE
                    && b.occupied().len() >= 16
                    && base + ORDER_VALUE[victim as usize] + 250 < alpha
                {
                    continue;
                }
            }
            self.transition_move(b, &n, m, p);
            self.history.push(game::key(&n));
            let value = self.q(&n, -beta, -alpha, p + 1);
            self.history.pop();
            let score = -value?;
            if score >= beta {
                return Some(score);
            }
            alpha = alpha.max(score);
        }
        Some(alpha)
    }
    fn node(
        &mut self,
        b: &Board,
        d: i32,
        mut alpha: i32,
        beta: i32,
        p: usize,
        context: u64,
    ) -> Option<i32> {
        if d <= 0 || p >= MAX - 1 {
            return self.q(b, alpha, beta, p);
        }
        self.tick()?;
        let check = !b.checkers().is_empty();
        if self.drawn(b) {
            return Some(if check && !game::has_legal(b) {
                -MATE + p as i32
            } else {
                0
            });
        }
        let k = *self.history.last().unwrap();
        let sig = tt_context(context, b);
        let entry = self.table.get(k);
        let first = entry.and_then(|e| e.best);
        if let Some(e) = entry {
            if !self.in_null && e.depth as i32 >= d && e.context == sig && p != 0 {
                let v = unpack(e.score, p);
                if e.bound == 1 || (e.bound == 2 && v >= beta) || (e.bound == 3 && v <= alpha) {
                    return Some(v);
                }
            }
        }
        let can_prune = p > 0
            && !check
            && beta == alpha + 1
            && alpha.abs() < MATE_RANGE
            && beta.abs() < MATE_RANGE
            && b.halfmove_clock() < 80
            && b.occupied().len() >= 10;
        let static_eval = if can_prune {
            Some(self.static_eval(b, p))
        } else {
            None
        };
        // Reverse futility at shallow non-PV nodes. A very high static margin
        // can establish a fail-high without a tactical probe; check and mate
        // windows are excluded.
        if d <= 6 && static_eval.is_some_and(|v| v >= beta + 85 * d) {
            // Short-circuit existence before a selective cutoff rather
            // than allocating/sorting all possible legal moves.
            return if game::has_legal(b) {
                static_eval
            } else {
                Some(0)
            };
        }
        // Null move is only a fail-high heuristic. Do not attempt it in a
        // principal variation, at root, in check, near a draw threshold or
        // mate bound, or in material-sparse positions prone to zugzwang.
        let pieces = b.colors(b.side_to_move()) & !(b.pieces(Piece::King) | b.pieces(Piece::Pawn));
        if !self.in_null
            && p > 0
            && d >= 4
            && beta == alpha + 1
            && beta.abs() < MATE_RANGE
            && !check
            && b.halfmove_clock() < 80
            && !pieces.is_empty()
            && static_eval.is_some_and(|v| v >= beta)
        {
            // Null search is never legal in a terminal position.
            if !game::has_legal(b) {
                return Some(0);
            }
            if let Some(pass) = b.null_move() {
                self.in_null = true;
                self.transition_pass(p);
                self.history.push(game::key(&pass));
                let reduction = 2 + d / 5;
                let result = self.node(&pass, d - 1 - reduction, -beta, -beta + 1, p + 1, 0);
                self.history.pop();
                self.in_null = false;
                let score = -result?;
                if score >= beta && score.abs() < MATE_RANGE {
                    return Some(score);
                }
            }
        }
        // Only allocate the full ordered move list when the node
        // actually survives the same pre-existing pruning checks.
        let mut moves = game::legal_moves(b);
        if moves.is_empty() {
            return Some(if check { -MATE + p as i32 } else { 0 });
        }
        self.sort(b, &mut moves, p, first);
        let orig = alpha;
        let mut best = -INF;
        let mut bestmove = None;
        let mut quiet_count = 0;
        for (i, &m) in moves.iter().enumerate() {
            let quiet = game::capture(b, m).is_none() && m.promotion.is_none();
            let n = game::after(b, m);
            if quiet {
                quiet_count += 1;
            }
            if can_prune
                && i != 0
                && quiet
                && n.checkers().is_empty()
                && ((d <= 4 && quiet_count > 3 + d * d)
                    || (d <= 3 && static_eval.is_some_and(|v| v + 100 + 100 * d <= alpha)))
            {
                continue;
            }
            if d == 1
                && i > 0
                && quiet
                && n.checkers().is_empty()
                && static_eval.is_some_and(|v| v + 220 <= alpha)
            {
                continue;
            }
            self.transition_move(b, &n, m, p);
            let nk = game::key(&n);
            let ctx = next_context(context, &n, nk);
            self.history.push(nk);
            let val = (|| -> Option<i32> {
                if i == 0 {
                    return self.node(&n, d - 1, -beta, -alpha, p + 1, ctx).map(|s| -s);
                }
                let reduction = if d >= 3 && i >= 3 && quiet && !check && n.checkers().is_empty() {
                    (1 + i32::from(i >= 7)
                        + i32::from(i >= 15 && d >= 5)
                        + i32::from(d >= 7 && i >= 6)
                        - i32::from(p == 0))
                    .clamp(0, d - 2)
                } else {
                    0
                };
                let mut score =
                    -self.node(&n, d - 1 - reduction, -alpha - 1, -alpha, p + 1, ctx)?;
                if reduction > 0 && score > alpha {
                    score = -self.node(&n, d - 1, -alpha - 1, -alpha, p + 1, ctx)?;
                }
                if score > alpha && score < beta {
                    score = -self.node(&n, d - 1, -beta, -alpha, p + 1, ctx)?;
                }
                Some(score)
            })();
            self.history.pop();
            let score = val?;
            if score > best {
                best = score;
                bestmove = Some(m);
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                if quiet {
                    self.reward(b, m, p, d);
                    // Reduce history values for previous quiets that failed to cut.
                    for &failed in &moves[..i] {
                        if failed.promotion.is_none() && game::capture(b, failed).is_none() {
                            let h = &mut self.quiet[b.side_to_move() as usize]
                                [failed.from as usize][failed.to as usize];
                            let penalty = (8 * d * d).min(1024);
                            *h -= penalty + *h * penalty / 16000;
                        }
                    }
                }
                break;
            }
        }
        if !self.in_null {
            self.table.put(Entry {
                key: k,
                context: sig,
                best: bestmove,
                score: packed(best, p),
                depth: d as u8,
                bound: if best <= orig {
                    3
                } else if best >= beta {
                    2
                } else {
                    1
                },
            });
        }
        Some(best)
    }
    fn line(&self, b: &Board, depth: u8) -> Vec<Move> {
        let mut pv = Vec::new();
        let mut n = b.clone();
        for _ in 0..depth {
            let Some(m) = self.table.get(game::key(&n)).and_then(|e| e.best) else {
                break;
            };
            if !n.is_legal(m) {
                break;
            }
            pv.push(m);
            n.play_unchecked(m);
        }
        pv
    }
}
/// History includes the current board; use game::position for UCI histories.
pub fn search(
    b: &Board,
    mut history: Vec<u64>,
    table: &mut Table,
    limits: Limits,
    stop: Arc<AtomicBool>,
    mut report: impl FnMut(&ResultLine),
) -> ResultLine {
    let start = Instant::now();
    let k = game::key(b);
    if history.last() != Some(&k) {
        history.push(k);
    }
    let context = initial_context(b, &history);
    let mut w = Worker {
        table,
        stop,
        begin: start,
        limits,
        nodes: 0,
        history,
        killers: [[None; 2]; MAX],
        quiet: [[[0; 64]; 64]; 2],
        in_null: false,
        #[cfg(all(feature = "nnue", not(feature = "gpu-backbone")))]
        accumulators: [crate::nnue::Accumulator::from_board(b); MAX],
    };
    let mut last = ResultLine {
        depth: 0,
        score: 0,
        nodes: 0,
        elapsed: Duration::ZERO,
        pv: game::legal_moves(b).into_iter().take(1).collect(),
    };
    if last.pv.is_empty() {
        last.score = if b.checkers().is_empty() { 0 } else { -MATE };
        return last;
    }
    if w.drawn(b) {
        return last;
    }
    for d in 1..=limits.depth.clamp(1, 96) {
        let window = if d >= 4 { 32 } else { INF };
        let lo = (last.score - window).max(-INF);
        let hi = (last.score + window).min(INF);
        let Some(mut score) = w.node(b, d as i32, lo, hi, 0, context) else {
            break;
        };
        if score <= lo || score >= hi {
            let Some(s) = w.node(b, d as i32, -INF, INF, 0, context) else {
                break;
            };
            score = s;
        }
        let pv = w.line(b, d);
        if !pv.is_empty() {
            last = ResultLine {
                depth: d,
                score,
                pv,
                nodes: w.nodes,
                elapsed: start.elapsed(),
            };
            report(&last);
        }
        if score.abs() >= MATE_RANGE && MATE - score.abs() <= d as i32 {
            break;
        }
    }
    last.nodes = w.nodes;
    last.elapsed = start.elapsed();
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gpu-hybrid")]
    #[test]
    fn fixed_blend_correction_is_bounded_and_antisymmetric() {
        for base in [-1200, -80, 0, 80, 1200] {
            for independent in [-29000, -170, 0, 170, 29000] {
                let v = crate::eval::blend_gpu(base, independent);
                assert!((v - base).abs() <= 64);
                assert_eq!(-v, crate::eval::blend_gpu(-base, -independent));
            }
        }
    }

    #[test]
    fn reciprocal_slot_index_matches_modulo_across_hash_sizes_and_keys() {
        for mb in [1, 3, 7, 16, 31] {
            let table = Table::new(mb);
            let n = table.slots.len();
            for k in [
                0u64,
                1,
                n as u64 - 1,
                n as u64,
                n as u64 + 1,
                u64::MAX - 1,
                u64::MAX,
            ] {
                assert_eq!(table.slot_index(k), (k as usize) % n);
            }
            let mut state = 0xc28e169dbae77145u64;
            for _ in 0..100_000 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                assert_eq!(table.slot_index(state), (state as usize) % n);
            }
        }
    }

    #[test]
    fn static_cache_respects_hash_budget_matches_uncached_and_clears() {
        for mb in [1, 16] {
            let mut table = Table::new(mb);
            assert!(
                table.slots.len() * std::mem::size_of::<Entry>()
                    + table.evaluations.len() * std::mem::size_of::<EvalEntry>()
                    <= mb * 1024 * 1024
            );
            let mut b = Board::default();
            for i in 0..30 {
                let expected = crate::eval::evaluate(&b);
                assert_eq!(table.static_eval(&b), expected);
                assert_eq!(table.static_eval(&b), expected);
                let moves = game::legal_moves(&b);
                if moves.is_empty() {
                    break;
                }
                b.play_unchecked(moves[(i * 13) % moves.len()]);
            }
            table.clear();
            assert!(table.evaluations.iter().all(|e| !e.valid));
        }
    }

    #[test]
    fn hypothetical_pass_cannot_claim_real_game_draws_or_write_bounds() {
        let (b, h) =
            game::position("startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8").unwrap();
        let key = game::key(&b);
        let mut table = Table::new(1);
        let mut w = Worker {
            table: &mut table,
            stop: Arc::new(AtomicBool::new(false)),
            begin: Instant::now(),
            limits: Limits {
                depth: 2,
                ..Default::default()
            },
            nodes: 0,
            history: h,
            killers: [[None; 2]; MAX],
            quiet: [[[0; 64]; 64]; 2],
            in_null: false,
            #[cfg(all(feature = "nnue", not(feature = "gpu-backbone")))]
            accumulators: [crate::nnue::Accumulator::from_board(&b); MAX],
        };
        assert!(w.drawn(&b));
        w.in_null = true;
        assert!(!w.drawn(&b));
        let n = w.history.len();
        assert!(w.node(&b, 1, -INF, INF, 1, 0).is_some());
        assert_eq!(w.history.len(), n);
        assert!(
            w.table.get(key).is_none(),
            "hypothetical positions must not write TT scores"
        );
        w.in_null = false;
        assert!(w.drawn(&b));
    }
}
