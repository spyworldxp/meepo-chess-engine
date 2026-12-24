//! Single-worker iterative deepening. A separate reader can stop the worker at
//! any node; interrupted iterations never replace the last completed result.
use crate::{
    eval::ORDER_VALUE,
    game,
    refinement::{Corrections, Refinement, RefinementStats},
    root::{Bound as RootBound, Coverage, RankedLine, RootOptions, RootPolicy},
};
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
    refinement: Refinement,
    corrections: Corrections,
    stats: RefinementStats,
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
            refinement: Refinement::Classic,
            corrections: Corrections::new(),
            stats: RefinementStats::default(),
            evaluations: vec![EvalEntry::default(); cache_count],
        }
    }
    pub fn clear(&mut self) {
        self.slots.fill(Entry::default());
        self.evaluations.fill(EvalEntry::default());
        self.corrections.clear();
        self.stats = RefinementStats::default();
    }
    pub fn set_refinement(&mut self, mode: Refinement) {
        if mode != self.refinement {
            self.clear();
            self.refinement = mode;
            self.corrections.configure(mode == Refinement::Correction);
        }
    }
    pub fn refinement_stats(&self) -> RefinementStats {
        self.stats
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
    pub lines: Vec<RankedLine>,
    pub coverage: Vec<Coverage>,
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

struct RootHints<'a> {
    prior: &'a [Coverage],
    static_scores: &'a [(Move, i32)],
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
    trace_root: bool,
    trace: Vec<Coverage>,
    excluded: [Option<Move>; MAX],
    verifying: bool,
    iteration: u8,
    evaluations: [Option<i32>; MAX],
    #[cfg(feature = "nnue")]
    accumulators: [crate::nnue::Accumulator; MAX],
}
impl Worker<'_> {
    fn raw_eval(&mut self, b: &Board, _ply: usize) -> i32 {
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
    fn correction_enabled(&self, b: &Board) -> bool {
        self.table.refinement == Refinement::Correction
            && !self.in_null
            && b.checkers().is_empty()
            && b.halfmove_clock() < 80
            && b.occupied().len() >= 10
    }
    fn static_eval(&mut self, b: &Board, p: usize) -> i32 {
        let raw = self.raw_eval(b, p);
        if self.correction_enabled(b) {
            let (adjust, hit) = self.table.corrections.read(Corrections::key(b));
            self.table.stats.correction_hits += u64::from(hit);
            (raw + adjust).clamp(-MATE_RANGE + 1, MATE_RANGE - 1)
        } else {
            raw
        }
    }
    fn learn_correction(
        &mut self,
        b: &Board,
        p: usize,
        d: i32,
        best: i32,
        window: (i32, i32),
        m: Option<Move>,
    ) {
        let (orig, beta) = window;
        // Only usable non-mate values from genuinely quiet lines; bounds can
        // update in their justified direction, never the reverse.
        if p == 0
            || d < 3
            || !self.correction_enabled(b)
            || best.abs() >= MATE_RANGE
            || orig >= MATE_RANGE
            || beta <= -MATE_RANGE
            || m.is_none_or(|m| {
                game::capture(b, m).is_some()
                    || m.promotion.is_some()
                    || !game::after(b, m).checkers().is_empty()
            })
        {
            return;
        }
        let key = Corrections::key(b);
        let raw = self.raw_eval(b, p);
        let corrected = raw + self.table.corrections.read(key).0;
        if best <= orig && best >= corrected || best >= beta && best <= corrected {
            return;
        }
        if self.table.corrections.learn(key, best - raw, d) {
            self.table.stats.correction_updates += 1;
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
        let excluded = self.excluded[p];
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
        let first = entry.and_then(|e| e.best).filter(|m| Some(*m) != excluded);
        if let Some(e) = entry {
            if excluded.is_none()
                && !self.in_null
                && e.depth as i32 >= d
                && e.context == sig
                && p != 0
            {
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
        if let Some(m) = excluded {
            moves.retain(|&a| a != m);
            if moves.is_empty() {
                return Some(beta - 1);
            }
        }
        let can_prune = excluded.is_none()
            && p > 0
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
        if self.table.refinement == Refinement::Adaptive {
            self.evaluations[p] = static_eval;
        }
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
        if excluded.is_none()
            && !self.in_null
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
        let mut extend = None;
        if self.table.refinement == Refinement::Singular
            && excluded.is_none()
            && !self.verifying
            && !self.in_null
            && !check
            && p > 0
            && p < 2 * usize::from(self.iteration)
            && d >= 6
            && b.halfmove_clock() < 70
            && b.occupied().len() >= 10
        {
            if let (Some(e), Some(m)) = (entry, first) {
                let v = unpack(e.score, p);
                if e.context == sig
                    && i32::from(e.depth) + 3 >= d
                    && matches!(e.bound, 1 | 2)
                    && v.abs() < MATE_RANGE - 256
                    && moves.contains(&m)
                {
                    let threshold = v - 25 - 4 * d;
                    self.excluded[p] = Some(m);
                    self.verifying = true;
                    let before = self.nodes;
                    let probe = self.node(b, (d - 2) / 2, threshold - 1, threshold, p, context);
                    self.excluded[p] = None;
                    self.verifying = false;
                    self.table.stats.singular_tests += 1;
                    self.table.stats.singular_nodes += self.nodes - before;
                    if probe? < threshold {
                        extend = Some(m);
                        self.table.stats.singular_extensions += 1;
                    }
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
            let trace_this = self.trace_root && p == 0;
            let before = self.nodes;
            let threshold = alpha;
            let mut reached = d;
            let mut probes = 1;
            self.transition_move(b, &n, m, p);
            let nk = game::key(&n);
            let ctx = next_context(context, &n, nk);
            self.history.push(nk);
            let child_depth = d - 1 + i32::from(extend == Some(m));
            let val = (|| -> Option<i32> {
                if i == 0 {
                    return self
                        .node(&n, child_depth, -beta, -alpha, p + 1, ctx)
                        .map(|s| -s);
                }
                let mut reduction = if excluded.is_none()
                    && d >= 3
                    && i >= 3
                    && quiet
                    && !check
                    && n.checkers().is_empty()
                {
                    (1 + i32::from(i >= 7)
                        + i32::from(i >= 15 && d >= 5)
                        + i32::from(d >= 7 && i >= 6)
                        - i32::from(p == 0))
                    .clamp(0, d - 2)
                } else {
                    0
                };
                let mut adaptive = false;
                if self.table.refinement == Refinement::Adaptive
                    && can_prune
                    && !self.in_null
                    && reduction > 0
                {
                    let history =
                        self.quiet[b.side_to_move() as usize][m.from as usize][m.to as usize];
                    let improving = if p >= 2 {
                        self.evaluations[p]
                            .zip(self.evaluations[p - 2])
                            .map(|(a, b)| a > b + 20)
                    } else {
                        None
                    };
                    let adjusted = if self.killers[p].contains(&Some(m))
                        || history > 768
                        || improving == Some(true)
                    {
                        reduction - 1
                    } else if history < -512 && improving == Some(false) {
                        reduction + 1
                    } else {
                        reduction
                    }
                    .clamp(0, d - 2);
                    self.table.stats.adaptive_more += u64::from(adjusted > reduction);
                    self.table.stats.adaptive_less += u64::from(adjusted < reduction);
                    adaptive = adjusted != reduction;
                    reduction = adjusted;
                }
                reached = child_depth + 1 - reduction;
                let mut score =
                    -self.node(&n, child_depth - reduction, -alpha - 1, -alpha, p + 1, ctx)?;
                if reduction > 0 && score > alpha {
                    reached = child_depth + 1;
                    probes += 1;
                    if adaptive {
                        self.table.stats.adaptive_verifications += 1;
                    }
                    score = -self.node(&n, child_depth, -alpha - 1, -alpha, p + 1, ctx)?;
                }
                if score > alpha && score < beta {
                    reached = child_depth + 1;
                    probes += 1;
                    score = -self.node(&n, child_depth, -beta, -alpha, p + 1, ctx)?;
                }
                Some(score)
            })();
            self.history.pop();
            let score = val?;
            if trace_this {
                let bound = if reached < d {
                    RootBound::Screened
                } else if score <= threshold {
                    RootBound::Upper
                } else if score >= beta {
                    RootBound::Lower
                } else {
                    RootBound::Exact
                };
                self.trace.push(Coverage {
                    mv: m,
                    score,
                    bound,
                    depth: reached as u8,
                    nodes: self.nodes - before,
                    probes,
                });
            }
            if score > best {
                best = score;
                bestmove = Some(m);
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                if quiet && excluded.is_none() {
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
        if excluded.is_none() && !self.in_null {
            if self.table.refinement == Refinement::Correction {
                self.learn_correction(b, p, d, best, (orig, beta), bestmove);
            }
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
    fn root_child(
        &mut self,
        b: &Board,
        m: Move,
        depth: u8,
        alpha: i32,
        beta: i32,
        context: u64,
    ) -> Option<i32> {
        let child = game::after(b, m);
        self.transition_move(b, &child, m, 0);
        let nk = game::key(&child);
        self.history.push(nk);
        let value = self.node(
            &child,
            i32::from(depth) - 1,
            -beta,
            -alpha,
            1,
            next_context(context, &child, nk),
        );
        self.history.pop();
        value.map(|v| -v)
    }
    fn root_iteration(
        &mut self,
        b: &Board,
        depth: u8,
        context: u64,
        options: &RootOptions,
        moves: &mut Vec<Move>,
        hints: RootHints<'_>,
    ) -> Option<(Vec<RankedLine>, Vec<Coverage>)> {
        let RootHints {
            prior,
            static_scores,
        } = hints;
        self.tick()?;
        let count = options.multipv.clamp(1, 16).min(moves.len());
        let mut exact: Vec<RankedLine> = Vec::with_capacity(count);
        let mut coverage = Vec::with_capacity(moves.len());
        let mut next_order = Vec::with_capacity(moves.len());
        // A fail-low score frequently equals alpha and gives almost no
        // information about a competitor's actual value. Give one or two of
        // these tied/plausible alternatives a wide-window verification,
        // selecting by prior bound then the independent static child score.
        // The verification is inside the original clock/node budget.
        let mut challenge = Vec::new();
        if options.policy == RootPolicy::Challenge && count == 1 && depth >= 4 {
            if let Some(lead) = prior
                .iter()
                .filter(|c| c.bound == RootBound::Exact)
                .map(|c| c.score)
                .max()
            {
                if lead.abs() < MATE_RANGE {
                    challenge = prior
                        .iter()
                        .filter(|c| {
                            c.mv != moves[0]
                                && c.score >= lead - 85
                                && c.bound != RootBound::Screened
                        })
                        .map(|c| c.mv)
                        .collect::<Vec<_>>();
                    challenge.sort_by_cached_key(|m| {
                        let c = prior.iter().find(|c| c.mv == *m).unwrap();
                        let stat = static_scores
                            .iter()
                            .find(|(mv, _)| mv == m)
                            .map_or(-INF, |(_, v)| *v);
                        (
                            std::cmp::Reverse(c.score),
                            std::cmp::Reverse(stat),
                            std::cmp::Reverse(c.nodes),
                        )
                    });
                    challenge.truncate(if depth >= 8 { 2 } else { 1 });
                }
            }
        }
        for (i, &m) in moves.iter().enumerate() {
            let t = self.nodes;
            let mut probes = 1;
            let mut reached = depth;
            let mut status = RootBound::Exact;
            let score = if exact.len() < count || challenge.contains(&m) {
                self.root_child(b, m, depth, -INF, INF, context)?
            } else {
                let threshold = exact[count - 1].score;
                // Only screen previously weak late quiets, and count reduced
                // failures as estimates, not full-depth bounds. A quiet that
                // stays within a margin of the leader receives full-depth work.
                let prior_score = prior.iter().find(|x| x.mv == m).map(|x| x.score);
                let quiet = m.promotion.is_none() && game::capture(b, m).is_none();
                let margin = 45 + 5 * i32::from(depth);
                let review = matches!(options.policy, RootPolicy::Review | RootPolicy::Challenge)
                    && count == 1
                    && depth >= 4
                    && i >= 4
                    && quiet
                    && b.checkers().is_empty()
                    && prior_score.is_some_and(|v| v < threshold - margin)
                    && game::after(b, m).checkers().is_empty()
                    && threshold.abs() < MATE_RANGE;
                if review {
                    let reduced = depth - 1 - u8::from(depth >= 8 && i >= 10);
                    let aim = threshold - margin;
                    let probe = self.root_child(b, m, reduced, aim - 1, aim, context)?;
                    if probe < aim {
                        reached = reduced;
                        status = RootBound::Screened;
                        probe
                    } else {
                        probes += 1;
                        let value =
                            self.root_child(b, m, depth, threshold, threshold + 1, context)?;
                        if value <= threshold {
                            status = RootBound::Upper;
                            value
                        } else {
                            probes += 1;
                            self.root_child(b, m, depth, -INF, INF, context)?
                        }
                    }
                } else {
                    let value = self.root_child(b, m, depth, threshold, threshold + 1, context)?;
                    if value <= threshold {
                        status = RootBound::Upper;
                        value
                    } else {
                        probes += 1;
                        self.root_child(b, m, depth, -INF, INF, context)?
                    }
                }
            };
            if status == RootBound::Exact {
                let child = game::after(b, m);
                let mut pv = vec![m];
                pv.extend(self.line(&child, depth.saturating_sub(1)));
                let rank = exact
                    .iter()
                    .position(|x| score > x.score)
                    .unwrap_or(exact.len());
                if rank < count {
                    exact.insert(rank, RankedLine { score, pv });
                    exact.truncate(count);
                }
            }
            coverage.push(Coverage {
                mv: m,
                score,
                bound: status,
                depth: reached,
                nodes: self.nodes - t,
                probes,
            });
            next_order.push(m);
        }
        // Stable score ordering preserves previous iteration as tie-break.
        // Verified top lines stay ahead of approximations at the same score.
        next_order.sort_by_cached_key(|m| {
            let c = coverage.iter().find(|x| x.mv == *m).unwrap();
            (
                std::cmp::Reverse(c.score),
                std::cmp::Reverse(c.bound == RootBound::Exact),
            )
        });
        *moves = next_order;
        Some((exact, coverage))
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
    history: Vec<u64>,
    table: &mut Table,
    limits: Limits,
    stop: Arc<AtomicBool>,
    report: impl FnMut(&ResultLine),
) -> ResultLine {
    search_classic(b, history, table, limits, stop, false, report)
}
fn search_classic(
    b: &Board,
    mut history: Vec<u64>,
    table: &mut Table,
    limits: Limits,
    stop: Arc<AtomicBool>,
    trace_root: bool,
    mut report: impl FnMut(&ResultLine),
) -> ResultLine {
    let start = Instant::now();
    table.stats = RefinementStats::default();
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
        trace_root,
        trace: vec![],
        excluded: [None; MAX],
        verifying: false,
        iteration: 0,
        evaluations: [None; MAX],
        #[cfg(feature = "nnue")]
        accumulators: [crate::nnue::Accumulator::from_board(b); MAX],
    };
    let mut last = ResultLine {
        depth: 0,
        score: 0,
        nodes: 0,
        elapsed: Duration::ZERO,
        pv: game::legal_moves(b).into_iter().take(1).collect(),
        lines: vec![],
        coverage: vec![],
    };
    if last.pv.is_empty() {
        last.score = if b.checkers().is_empty() { 0 } else { -MATE };
        return last;
    }
    if w.drawn(b) {
        return last;
    }
    for d in 1..=limits.depth.clamp(1, 96) {
        w.iteration = d;
        let window = if d >= 4 { 32 } else { INF };
        let lo = (last.score - window).max(-INF);
        let hi = (last.score + window).min(INF);
        w.trace.clear();
        let Some(mut score) = w.node(b, d as i32, lo, hi, 0, context) else {
            break;
        };
        if score <= lo || score >= hi {
            w.trace.clear();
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
                lines: vec![],
                coverage: if trace_root { w.trace.clone() } else { vec![] },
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

/// UCI analysis and optional root-strength experiments remain opt-in; normal
/// single-PV play retains the established classic search.
pub fn search_with_root(
    b: &Board,
    mut history: Vec<u64>,
    table: &mut Table,
    limits: Limits,
    options: &RootOptions,
    stop: Arc<AtomicBool>,
    mut report: impl FnMut(&ResultLine),
) -> ResultLine {
    if options.policy == RootPolicy::Classic && options.restrict.is_none() && options.multipv <= 1 {
        return search_classic(b, history, table, limits, stop, options.trace, report);
    }
    let start = Instant::now();
    table.stats = RefinementStats::default();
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
        trace_root: false,
        trace: vec![],
        excluded: [None; MAX],
        verifying: false,
        iteration: 0,
        evaluations: [None; MAX],
        #[cfg(feature = "nnue")]
        accumulators: [crate::nnue::Accumulator::from_board(b); MAX],
    };
    let mut moves = game::legal_moves(b);
    if let Some(filter) = &options.restrict {
        moves.retain(|m| filter.contains(m))
    }
    let hint = w.table.get(k).and_then(|e| e.best);
    w.sort(b, &mut moves, 0, hint);
    let mut last = ResultLine {
        depth: 0,
        score: 0,
        nodes: 0,
        elapsed: Duration::ZERO,
        pv: moves.first().copied().into_iter().collect(),
        lines: vec![],
        coverage: vec![],
    };
    if moves.is_empty() {
        if !game::has_legal(b) && !b.checkers().is_empty() {
            last.score = -MATE;
        }
        return last;
    }
    if w.drawn(b) {
        return last;
    }
    let mut static_scores = Vec::new();
    if options.policy == RootPolicy::Challenge && options.multipv <= 1 {
        // Count child evaluation as a node and permit cancellation even in
        // this single prepass; does not reinitialize the search time.
        for &m in &moves {
            if w.tick().is_none() {
                last.nodes = w.nodes;
                last.elapsed = start.elapsed();
                return last;
            }
            let child = game::after(b, m);
            w.transition_move(b, &child, m, 0);
            static_scores.push((m, -w.static_eval(&child, 1)));
        }
    }
    for depth in 1..=limits.depth.clamp(1, 96) {
        w.iteration = depth;
        let Some((lines, coverage)) = w.root_iteration(
            b,
            depth,
            context,
            options,
            &mut moves,
            RootHints {
                prior: &last.coverage,
                static_scores: &static_scores,
            },
        ) else {
            break;
        };
        if lines.is_empty() {
            break;
        }
        last = ResultLine {
            depth,
            score: lines[0].score,
            pv: lines[0].pv.clone(),
            nodes: w.nodes,
            elapsed: start.elapsed(),
            lines,
            coverage,
        };
        report(&last);
        if options.multipv <= 1
            && last.score.abs() >= MATE_RANGE
            && MATE - last.score.abs() <= i32::from(depth)
        {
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

    #[test]
    fn singular_excluded_root_does_not_reuse_or_store_its_unrestricted_bound() {
        let b = Board::default();
        let key = game::key(&b);
        let context = initial_context(&b, &[key]);
        let sig = tt_context(context, &b);
        let m = game::parse_move(&b, "e2e4").unwrap();
        let mut t = Table::new(1);
        t.set_refinement(Refinement::Singular);
        let e = Entry {
            key,
            context: sig,
            best: Some(m),
            score: 17222,
            depth: 9,
            bound: 1,
        };
        t.put(e);
        let mut w = Worker {
            table: &mut t,
            stop: Arc::new(AtomicBool::new(false)),
            begin: Instant::now(),
            limits: Limits::default(),
            nodes: 0,
            history: vec![key],
            killers: [[None; 2]; MAX],
            quiet: [[[0; 64]; 64]; 2],
            in_null: false,
            trace_root: false,
            trace: vec![],
            excluded: [None; MAX],
            verifying: true,
            iteration: 7,
            evaluations: [None; MAX],
            #[cfg(feature = "nnue")]
            accumulators: [crate::nnue::Accumulator::from_board(&b); MAX],
        };
        w.excluded[1] = Some(m);
        let value = w.node(&b, 2, -INF, INF, 1, context).unwrap();
        assert_ne!(value, 17222);
        assert_eq!(w.table.get(key).unwrap().score, 17222);
        assert_eq!(w.history, vec![key]);
    }
    #[test]
    fn stopped_singular_verification_restores_exclusion_and_history() {
        let b = Board::default();
        let key = game::key(&b);
        let context = initial_context(&b, &[key]);
        let sig = tt_context(context, &b);
        let m = game::parse_move(&b, "e2e4").unwrap();
        let mut t = Table::new(1);
        t.set_refinement(Refinement::Singular);
        t.put(Entry {
            key,
            context: sig,
            best: Some(m),
            score: 100,
            depth: 5,
            bound: 1,
        });
        let mut w = Worker {
            table: &mut t,
            stop: Arc::new(AtomicBool::new(false)),
            begin: Instant::now(),
            limits: Limits {
                nodes: 1,
                ..Default::default()
            },
            nodes: 0,
            history: vec![key],
            killers: [[None; 2]; MAX],
            quiet: [[[0; 64]; 64]; 2],
            in_null: false,
            trace_root: false,
            trace: vec![],
            excluded: [None; MAX],
            verifying: false,
            iteration: 7,
            evaluations: [None; MAX],
            #[cfg(feature = "nnue")]
            accumulators: [crate::nnue::Accumulator::from_board(&b); MAX],
        };
        assert!(w.node(&b, 6, -INF, INF, 1, context).is_none());
        assert_eq!(w.table.stats.singular_tests, 1);
        assert_eq!(w.excluded[1], None);
        assert!(!w.verifying);
        assert_eq!(w.history, vec![key]);
        assert!(!w.in_null);
        assert_eq!(w.table.get(key).unwrap().score, 100);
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
            trace_root: false,
            trace: vec![],
            excluded: [None; MAX],
            verifying: false,
            iteration: 0,
            evaluations: [None; MAX],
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
