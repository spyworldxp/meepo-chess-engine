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
    evaluations: Vec<EvalEntry>,
    #[cfg(all(feature = "pretrained", not(any(feature = "nnue", feature = "fitted"))))]
    net: crate::pretrained::Cache,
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
            #[cfg(all(feature = "pretrained", not(any(feature = "nnue", feature = "fitted"))))]
            net: crate::pretrained::Cache::default(),
            slots: vec![Entry::default(); count],
            evaluations: vec![EvalEntry::default(); cache_count],
        }
    }
    pub fn clear(&mut self) {
        self.slots.fill(Entry::default());
        self.evaluations.fill(EvalEntry::default());
    }
    #[cfg(any(not(feature = "nnue"), test))]
    fn static_eval(&mut self, b: &Board) -> i32 {
        #[cfg(all(feature = "pretrained", not(any(feature = "nnue", feature = "fitted"))))]
        {
            let key = b.hash();
            let idx = key as usize & (self.evaluations.len() - 1);
            let e = self.evaluations[idx];
            if e.valid && e.key == key {
                return i32::from(e.score);
            }
            let score = crate::eval::conversion(b).unwrap_or_else(|| self.net.score(b));
            self.evaluations[idx] = EvalEntry {
                key,
                score: score as i16,
                valid: true,
            };
            score
        }
        #[cfg(not(all(feature = "pretrained", not(any(feature = "nnue", feature = "fitted")))))]
        self.cached_eval(b, || crate::eval::evaluate(b))
    }
    #[cfg(not(all(feature = "pretrained", not(any(feature = "nnue", feature = "fitted")))))]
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
    fn get(&self, k: u64) -> Option<Entry> {
        let e = self.slots[(k as usize) % self.slots.len()];
        (e.bound != 0 && e.key == k).then_some(e)
    }
    fn put(&mut self, e: Entry) {
        let i = e.key as usize % self.slots.len();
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
    /// Probe visits are included in nodes, not extra work beyond the limiter.
    pub threat_nodes: u64,
    pub threat_proofs: usize,
    pub threat_vetoes: usize,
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
    excluded: Vec<Move>,
    root_best: Option<Move>,
    #[cfg(feature = "nnue")]
    accumulators: [crate::nnue::Accumulator; MAX],
}
impl Worker<'_> {
    fn static_eval(&mut self, b: &Board, _ply: usize) -> i32 {
        #[cfg(feature = "nnue")]
        {
            let accumulator = &self.accumulators[_ply];
            self.table.cached_eval(b, || {
                crate::eval::conversion(b).unwrap_or_else(|| accumulator.score(b))
            })
        }
        #[cfg(not(feature = "nnue"))]
        {
            self.table.static_eval(b)
        }
    }
    #[cfg(feature = "nnue")]
    fn transition_move(&mut self, b: &Board, n: &Board, m: Move, p: usize) {
        self.accumulators[p + 1] = self.accumulators[p].after_move(b, n, m);
    }
    #[cfg(not(feature = "nnue"))]
    #[inline(always)]
    fn transition_move(&mut self, _b: &Board, _n: &Board, _m: Move, _p: usize) {}
    #[cfg(feature = "nnue")]
    fn transition_pass(&mut self, p: usize) {
        self.accumulators[p + 1] = self.accumulators[p];
    }
    #[cfg(not(feature = "nnue"))]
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
        if !game::has_legal(b) {
            return Some(if check { -MATE + p as i32 } else { 0 });
        }
        if self.drawn(b) {
            return Some(0);
        }
        if p >= MAX - 1 {
            return Some(self.static_eval(b, p));
        }
        let stand = if !check {
            let score = self.static_eval(b, p);
            if score >= beta {
                return Some(score);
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
        b.generate_moves(|mut group| {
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
        let mut moves = game::legal_moves(b);
        if moves.is_empty() {
            return Some(if check { -MATE + p as i32 } else { 0 });
        }
        if p == 0 && !self.excluded.is_empty() {
            moves.retain(|m| !self.excluded.contains(m));
            debug_assert!(!moves.is_empty());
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
            return static_eval;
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
        if p == 0 {
            self.root_best = bestmove;
        }
        // A restricted-root decision is not an unrestricted TT score.
        if !self.in_null && (p != 0 || self.excluded.is_empty()) {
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
        for ply in 0..depth {
            let first = if ply == 0 {
                self.root_best
            } else {
                self.table.get(game::key(&n)).and_then(|e| e.best)
            };
            let Some(m) = first else {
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
// Restore only a line that really completed. Without one, keep the last actual
// result until a restricted re-search finishes. The final counters separately
// report proofs and applied vetoes in case time expires in that gap.
fn restore_line(last: &mut ResultLine, completed: &[ResultLine], excluded: &[Move]) -> bool {
    if last.pv.first().is_some_and(|m| excluded.contains(m)) {
        if let Some(old) = completed
            .iter()
            .rev()
            .find(|r| !excluded.contains(&r.pv[0]))
        {
            *last = old.clone();
            return true;
        }
    }
    false
}
fn applied_vetoes(line: &ResultLine, excluded: &[Move]) -> usize {
    excluded
        .iter()
        .filter(|m| Some(*m) != line.pv.first())
        .count()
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
        excluded: Vec::new(),
        root_best: None,
        #[cfg(feature = "nnue")]
        accumulators: [crate::nnue::Accumulator::from_board(b); MAX],
    };
    let mut last = ResultLine {
        depth: 0,
        score: 0,
        nodes: 0,
        elapsed: Duration::ZERO,
        pv: game::legal_moves(b).into_iter().take(1).collect(),
        threat_nodes: 0,
        threat_proofs: 0,
        threat_vetoes: 0,
    };
    if last.pv.is_empty() {
        last.score = if b.checkers().is_empty() { 0 } else { -MATE };
        return last;
    }
    if w.drawn(b) {
        return last;
    }
    let legal_count = game::legal_moves(b).len();
    let mut inspected = Vec::new();
    let mut completed: Vec<ResultLine> = Vec::new();
    let mut proof_nodes = 0;
    let mut republish = false;
    // No node is "free": root verification consumes at most one eighth of a
    // finite budget, with absolute limits for timed and depth-only searches.
    let quota = (limits.nodes / 8).min(4096);
    'deepening: for d in 1..=limits.depth.clamp(1, 96) {
        loop {
            let window = if d >= 4 { 32 } else { INF };
            let lo = (last.score - window).max(-INF);
            let hi = (last.score + window).min(INF);
            let Some(mut score) = w.node(b, d as i32, lo, hi, 0, context) else {
                break 'deepening;
            };
            if score <= lo || score >= hi {
                let Some(s) = w.node(b, d as i32, -INF, INF, 0, context) else {
                    break 'deepening;
                };
                score = s;
            }
            let pv = w.line(b, d);
            if let Some(&mv) = pv.first() {
                if d >= 3
                    && score.abs() < MATE_RANGE
                    && proof_nodes < quota
                    && w.excluded.len() + 1 < legal_count
                    && !inspected.contains(&mv)
                {
                    inspected.push(mv);
                    let n = game::after(b, mv);
                    if crate::threat::exposed(&n) {
                        // Reserve a short burst per PV and cache the attempt only
                        // within this search/real history. A new UCI root is clean.
                        let end = (proof_nodes + 1536).min(quota);
                        let mut trail = w.history.clone();
                        trail.push(game::key(&n));
                        let proven = crate::threat::proves_mate(&n, &mut trail, || {
                            if proof_nodes >= end || w.tick().is_none() {
                                false
                            } else {
                                proof_nodes += 1;
                                true
                            }
                        });
                        if proven {
                            w.excluded.push(mv);
                            // If a stop interrupts the re-search, retain an
                            // already completed legal alternative when one
                            // exists; don't invent a PV or a mate score.
                            republish |= restore_line(&mut last, &completed, &w.excluded);
                            continue; // Re-search real alternatives; never just pick an unchecked fallback.
                        }
                    }
                }
                last = ResultLine {
                    depth: d,
                    score,
                    pv,
                    threat_nodes: proof_nodes,
                    threat_proofs: w.excluded.len(),
                    threat_vetoes: w.excluded.len(),
                    nodes: w.nodes,
                    elapsed: start.elapsed(),
                };
                // At most one prior complete PV per distinct root move.
                completed.retain(|r| r.pv[0] != mv);
                completed.push(last.clone());
                report(&last);
                republish = false;
            }
            if score.abs() >= MATE_RANGE && MATE - score.abs() <= d as i32 {
                break 'deepening;
            }
            break;
        }
    }
    last.threat_nodes = proof_nodes;
    last.threat_proofs = w.excluded.len();
    last.threat_vetoes = applied_vetoes(&last, &w.excluded);
    last.nodes = w.nodes;
    last.elapsed = start.elapsed();
    if republish {
        report(&last);
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_recheck_uses_a_completed_alternative_not_a_fabricated_line() {
        let (b, _) = game::position("startpos").unwrap();
        let m = game::legal_moves(&b);
        let make = |depth, mv, score| ResultLine {
            depth,
            pv: vec![mv],
            score,
            nodes: 0,
            elapsed: Duration::ZERO,
            threat_nodes: 0,
            threat_proofs: 0,
            threat_vetoes: 0,
        };
        let alt = make(1, m[0], 30);
        let mut last = make(2, m[1], 17);
        let old = vec![alt.clone(), last.clone()];
        assert!(restore_line(&mut last, &old, &[m[1]]));
        assert_eq!(
            (last.depth, last.score, last.pv.clone()),
            (1, 30, alt.pv.clone())
        );
        assert_eq!(applied_vetoes(&last, &[m[1]]), 1);
        // No complete alternate exists. We don't mark the returned move as
        // successfully vetoed or invent a score for some unsearched move.
        assert!(!restore_line(&mut last, &old, &[m[0], m[1]]));
        assert_eq!(applied_vetoes(&last, &[m[0], m[1]]), 1);
    }
    #[cfg(all(feature = "pretrained", not(any(feature = "fitted", feature = "nnue"))))]
    #[test]
    fn finite_budget_before_during_and_after_real_proof_research() {
        let (b, h) =
            game::position("fen r4rk1/4b1p1/bq2p3/1pppR1PQ/p7/2PP2P1/PP3PB1/R5K1 b - - 0 22")
                .unwrap();
        let bad = game::parse_move(&b, "a8a7").unwrap();
        for n in [2500, 2550, 16000] {
            let mut announced = vec![];
            let r = search(
                &b,
                h.clone(),
                &mut Table::new(16),
                Limits {
                    nodes: n,
                    ..Default::default()
                },
                Arc::new(AtomicBool::new(false)),
                |r| announced = r.pv.clone(),
            );
            assert!(r.nodes <= n && r.threat_nodes <= n / 8);
            assert_eq!(r.pv, announced);
            let mut board = b.clone();
            for &m in &r.pv {
                assert!(board.is_legal(m));
                board.play_unchecked(m);
            }
            if n == 2500 {
                assert_eq!(r.threat_proofs, 0);
                assert_eq!(r.pv[0], bad);
            } else {
                assert!(r.threat_vetoes > 0);
                assert_ne!(r.pv[0], bad);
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
            excluded: Vec::new(),
            root_best: None,
            #[cfg(feature = "nnue")]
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
