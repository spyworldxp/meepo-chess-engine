//! Single-worker iterative deepening. A separate reader can stop the worker at
//! any node; interrupted iterations never replace the last completed result.
use crate::{
    eval::{evaluate, ORDER_VALUE},
    game,
};
use cozy_chess::{Board, Move};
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

pub struct Table {
    slots: Vec<Entry>,
}
impl Table {
    pub fn new(mb: usize) -> Self {
        let count = (mb.clamp(1, 256) * 1024 * 1024 / std::mem::size_of::<Entry>()).max(1);
        Self {
            slots: vec![Entry::default(); count],
        }
    }
    pub fn clear(&mut self) {
        self.slots.fill(Entry::default());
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
}
impl Worker<'_> {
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
        b.halfmove_clock() >= 100 || game::insufficient(b) || game::repeated(b, &self.history)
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
            return Some(evaluate(b));
        }
        if !check {
            let stand = evaluate(b);
            if stand >= beta {
                return Some(stand);
            }
            alpha = alpha.max(stand);
        }
        let mut moves = Vec::with_capacity(if check { 16 } else { 8 });
        b.generate_moves(|g| {
            for m in g {
                if check || m.promotion.is_some() || game::capture(b, m).is_some() {
                    moves.push(m);
                }
            }
            false
        });
        self.sort(b, &mut moves, p, None);
        for m in moves {
            let n = game::after(b, m);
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
            if e.depth as i32 >= d && e.context == sig && p != 0 {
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
        self.sort(b, &mut moves, p, first);
        let orig = alpha;
        let mut best = -INF;
        let mut bestmove = None;
        for (i, m) in moves.into_iter().enumerate() {
            let quiet = game::capture(b, m).is_none() && m.promotion.is_none();
            let n = game::after(b, m);
            let nk = game::key(&n);
            let ctx = next_context(context, &n, nk);
            self.history.push(nk);
            let val = (|| -> Option<i32> {
                if i == 0 {
                    return self.node(&n, d - 1, -beta, -alpha, p + 1, ctx).map(|s| -s);
                }
                let reduction =
                    if d >= 3 && i >= 4 && p != 0 && quiet && !check && n.checkers().is_empty() {
                        1 + i32::from(d >= 7 && i >= 10)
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
                }
                break;
            }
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
