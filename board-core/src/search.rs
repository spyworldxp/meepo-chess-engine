//! Independent iterative alpha-beta workers; Lazy SMP shares only the TT and search limits.
use crate::ordering::{OrderedMoves, OrderingState};
use crate::tt::{Bound, Table};
use crate::{evaluate, is_material_draw, Move, MoveList, Position, EMPTY, EN_PASSANT};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const MATE: i32 = 30_000;
const INF: i32 = MATE + 1;
pub(crate) const MAX_PLY: usize = 96;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Requested main-search plies; clamped to 64. Quiescence can go beyond that.
    pub depth: u8,
    pub nodes: Option<u64>,
    pub deadline: Option<Instant>,
    pub quiescence: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            depth: 4,
            nodes: None,
            deadline: None,
            quiescence: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    /// From the root side's perspective. Mate is +/- (MATE - plies from root).
    /// An interrupted iteration supplies no score or mate claim. With no completed
    /// iteration the fallback score is zero, except for a verified terminal root.
    pub score: i32,
    /// Last *fully completed* iteration. Zero also denotes an emergency fallback.
    pub depth: u8,
    /// Cumulative over iterations; a horizon node entering quiescence counts once.
    pub nodes: u64,
}

/// Defaults preserve the Stage 3 tree. The Stage 4 UCI binary explicitly opts in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchFeatures {
    pub pvs: bool,
    pub null_move: bool,
    pub lmr: bool,
    pub check_extension: bool,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchStats {
    pub scouts: u64,
    pub q_evasions: u64,
    pub q_promotions: u64,
    pub null_probes: u64,
    pub reductions: u64,
    pub reduction_researches: u64,
    pub null_cutoffs: u64,
    pub check_extensions: u64,
    pub pvs_researches: u64,
}

/// Total search lanes, including the calling worker. UCI I/O is separate.
pub const MAX_THREADS: usize = 16;

struct WorkerMemory {
    features: SearchFeatures,
    stats: SearchStats,
    tt: Arc<Table>,
    ordering: OrderingState,
    #[cfg(test)]
    audited_nodes: u64,
}
impl WorkerMemory {
    fn new(tt: Arc<Table>, features: SearchFeatures) -> Self {
        Self {
            tt,
            features,
            stats: SearchStats::default(),
            ordering: OrderingState::new(),
            #[cfg(test)]
            audited_nodes: 0,
        }
    }
    fn clear(&mut self) {
        self.ordering = OrderingState::new();
        self.stats = SearchStats::default();
    }
}

/// Per-engine memory: one shared hash allocation; private histories per worker.
/// Worker setup and joins live outside the recursive/iterative search kernel.
pub struct SearchMemory {
    nnue: bool,
    primary: WorkerMemory,
    helpers: Vec<WorkerMemory>,
    #[cfg(test)]
    audit_workers: bool,
}
impl SearchMemory {
    pub fn new(hash_mb: usize) -> Self {
        Self {
            nnue: false,
            primary: WorkerMemory::new(Arc::new(Table::new(hash_mb)), SearchFeatures::default()),
            helpers: Vec::new(),
            #[cfg(test)]
            audit_workers: false,
        }
    }
    pub fn set_threads(&mut self, requested: usize) {
        let hardware = std::thread::available_parallelism().map_or(1, usize::from);
        let total = requested.clamp(1, MAX_THREADS).min(hardware);
        self.helpers.resize_with(total - 1, || {
            WorkerMemory::new(Arc::clone(&self.primary.tt), self.primary.features)
        });
    }
    pub fn threads(&self) -> usize {
        self.helpers.len() + 1
    }
    pub fn set_features(&mut self, features: SearchFeatures) {
        if self.primary.features != features {
            self.clear();
            self.primary.features = features;
            for w in &mut self.helpers {
                w.features = features;
            }
        }
    }
    pub fn stats(&self) -> SearchStats {
        let mut out = self.primary.stats;
        for w in &self.helpers {
            let s = w.stats;
            out.scouts += s.scouts;
            out.q_evasions += s.q_evasions;
            out.q_promotions += s.q_promotions;
            out.null_probes += s.null_probes;
            out.reductions += s.reductions;
            out.reduction_researches += s.reduction_researches;
            out.null_cutoffs += s.null_cutoffs;
            out.check_extensions += s.check_extensions;
            out.pvs_researches += s.pvs_researches;
        }
        out
    }
    pub fn clear(&mut self) {
        self.primary.tt.clear();
        self.primary.clear();
        for h in &mut self.helpers {
            h.clear();
        }
    }
    pub fn search(
        &mut self,
        p: &mut Position,
        history: &[u64],
        limits: Limits,
        stop: &AtomicBool,
        use_tt: bool,
        order: bool,
    ) -> SearchResult {
        if self.nnue != p.acc.enabled {
            self.clear();
            self.nnue = p.acc.enabled;
        }
        self.primary.stats = SearchStats::default();
        for w in &mut self.helpers {
            w.stats = SearchStats::default();
        }
        if self.helpers.is_empty()
            || limits.nodes == Some(0)
            || stop.load(Ordering::Relaxed)
            || limits.deadline.is_some_and(|d| Instant::now() >= d)
        {
            return search_inner(
                p,
                history,
                limits,
                stop,
                Some(&mut self.primary),
                use_tt,
                order,
                Lane::default(),
            );
        }
        let shared = Shared {
            #[cfg(test)]
            audit: self.audit_workers,
            claimed: AtomicU64::new(0),
            finished: AtomicBool::new(false),
        };
        let seed = &*p;
        let primary = &mut self.primary;
        let helpers = &mut self.helpers;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(helpers.len());
            for (i, helper) in helpers.iter_mut().enumerate() {
                let mut board = seed.clone();
                let lane = Lane {
                    id: i + 1,
                    shared: Some(&shared),
                };
                // If the OS denies another thread, degrade to the already-running
                // lanes; their node accounting and cancellation remain exact.
                if let Ok(handle) = std::thread::Builder::new()
                    .name(format!("meepo-smp-{}", lane.id))
                    .stack_size(8 * 1024 * 1024)
                    .spawn_scoped(scope, move || {
                        search_inner(
                            &mut board,
                            history,
                            limits,
                            stop,
                            Some(helper),
                            use_tt,
                            order,
                            lane,
                        )
                    })
                {
                    handles.push(handle);
                }
            }
            let mut main_board = seed.clone();
            let main = search_inner(
                &mut main_board,
                history,
                limits,
                stop,
                Some(primary),
                use_tt,
                order,
                Lane {
                    id: 0,
                    shared: Some(&shared),
                },
            );
            let mut results = [main; MAX_THREADS];
            let len = 1 + handles.len();
            for (i, handle) in handles.into_iter().enumerate() {
                results[i + 1] = handle.join().expect("Lazy SMP worker panicked");
            }
            arbitrate(&results[..len])
        })
    }
}

struct Shared {
    // CAS is needed only in node-limited searches. Clock/depth searches count
    // locally and sum after all joins, without contending on a global counter.
    #[cfg(test)]
    audit: bool,
    claimed: AtomicU64,
    finished: AtomicBool,
}
#[derive(Clone, Copy, Default)]
struct Lane<'a> {
    id: usize,
    shared: Option<&'a Shared>,
}

/// Only completed full-window root iterations participate. Among equally deep
/// results prefer the move with the most same-depth votes, then the lowest worker
/// ID. A speculative high score from an incomplete or shallower line cannot win.
fn arbitrate(results: &[SearchResult]) -> SearchResult {
    let deepest = results.iter().map(|r| r.depth).max().unwrap();
    let mut chosen = results[0];
    let mut votes = 0;
    for r in results.iter().filter(|r| r.depth == deepest) {
        let support = results
            .iter()
            .filter(|s| s.depth == deepest && s.best_move == r.best_move)
            .count();
        if support > votes {
            chosen = *r;
            votes = support;
        }
    }
    chosen.nodes = results.iter().map(|r| r.nodes).sum();
    chosen
}

struct Context<'a> {
    null_floor: Option<usize>,
    features: SearchFeatures,
    stats: SearchStats,
    memory: Option<&'a mut WorkerMemory>,
    lane: Lane<'a>,
    use_tt: bool,
    order: bool,
    limits: Limits,
    stop: &'a AtomicBool,
    history: &'a [u64],
    // For node ply N, [0..N] is precisely its ancestors, including the root.
    path: [u64; MAX_PLY],
    nodes: u64,
}

impl Context<'_> {
    fn interrupted(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self
                .lane
                .shared
                .is_some_and(|s| s.finished.load(Ordering::Relaxed))
            || self.limits.deadline.is_some_and(|d| Instant::now() >= d)
    }

    fn enter(&mut self) -> Option<()> {
        if self.interrupted() || self.limits.nodes.is_some_and(|n| self.nodes >= n) {
            return None;
        }
        if let (Some(shared), Some(limit)) = (self.lane.shared, self.limits.nodes) {
            // Claim exactly one node across the whole search. The final node is
            // allowed to finish; cancellation is distinct from exhausted permits.
            let mut n = shared.claimed.load(Ordering::Relaxed);
            loop {
                if n >= limit {
                    return None;
                }
                match shared.claimed.compare_exchange_weak(
                    n,
                    n + 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => n = actual,
                }
            }
        }
        self.nodes += 1;
        Some(())
    }

    fn drawn(&self, p: &Position, ply: usize) -> bool {
        p.halfmove >= 100 || is_material_draw(p) || {
            // Need two *earlier* occurrences. Exact position identity includes turn,
            // castling rights and legally effective ep. Pawn moves/captures reset
            // the window; a FEN's clock alone never invents any prior positions.
            let history = if self.null_floor.is_none() {
                self.history
            } else {
                &[]
            };
            self.path[self.null_floor.unwrap_or(0)..ply]
                .iter()
                .rev()
                .chain(history.iter().rev())
                .take(p.halfmove as usize)
                .filter(|&&key| key == p.key())
                .nth(1)
                .is_some()
        }
    }

    /// None means interrupted (not a score or an alpha-beta cutoff).
    fn visit(
        &mut self,
        p: &mut Position,
        depth: u8,
        ply: usize,
        alpha: i32,
        beta: i32,
    ) -> Option<(i32, Option<Move>)> {
        self.node(p, depth, ply, alpha, beta, false)
    }

    fn node(
        &mut self,
        p: &mut Position,
        depth: u8,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        q_only: bool,
    ) -> Option<(i32, Option<Move>)> {
        self.enter()?;
        #[cfg(test)]
        if self.lane.shared.is_some_and(|s| s.audit) {
            stage6_tests::audit_position(p);
        }
        let mut moves = p.legal_moves();
        // Different legal sibling order in the top two plies seeds independent
        // trees; order class and TT priority remain untouched. Lane 0 is unchanged.
        if self.lane.id != 0 && ply < 2 {
            moves.rotate(self.lane.id * 7 + ply * 3);
        }
        if let Some(score) = terminal(p, &moves, ply) {
            return Some((score, None));
        }
        if self.drawn(p, ply) {
            return Some((0, None));
        }

        let checked = p.in_check(p.side_to_move());
        let depth = if self.features.check_extension && !q_only && checked && ply < MAX_PLY {
            self.stats.check_extensions += 1;
            depth + 1
        } else {
            depth
        };
        let horizon = depth == 0;
        let leaf = if horizon {
            q_mode(self.limits.quiescence, checked)
        } else {
            Leaf::Main
        };
        if ply == MAX_PLY
            && (leaf != Leaf::Static || (self.features.check_extension && !q_only && checked))
        {
            return None; // don't silently stand pat at a live checked horizon.
        }
        if leaf == Leaf::Static {
            return Some((evaluate(p), None));
        }
        self.path[ply] = p.key();
        // Fifty-move and threefold draws can change an entire minimax path, not
        // just a terminal node. At halfmove == 0 no previous position survives
        // the reversible-move window. Other positions supply a move hint only.
        // Keep quiescence separate and do not use a deeper horizon as an exact
        // shallower result. Test TT moves against this actual node's legal list.
        let score_safe = p.halfmove == 0 && !self.features.null_move && !self.features.lmr;
        let mut hint = None;
        if self.null_floor.is_none() && self.use_tt && !horizon {
            let (stored_move, cached) = self.memory.as_ref().unwrap().tt.probe(
                p.key(),
                depth,
                ply,
                score_safe,
                self.limits.quiescence,
                alpha,
                beta,
            );
            hint = stored_move.filter(|m| moves.as_slice().contains(m));
            if let (Some(mv), Some(score)) = (hint, cached) {
                return Some((score, Some(mv)));
            }
        }
        // A pass is a counterfactual, not a played move. It gets a private
        // board and repetition boundary, and neither reads nor populates TT.
        // Ban further nulls throughout that subtree (stronger than consecutive).
        if self.features.null_move
            && self.null_floor.is_none()
            && null_eligible(p, depth, checked, alpha, beta)
            && evaluate(p) >= beta
        {
            self.stats.null_probes += 1;
            let mut passed = p.after_null();
            self.null_floor = Some(ply + 1);
            let probe = self.node(&mut passed, depth - 3, ply + 1, -beta, 1 - beta, false);
            self.null_floor = None; // restore even when cancelled
            if null_cutoff(-probe?.0, beta) {
                self.stats.null_cutoffs += 1;
                return Some((beta, None)); // a lower bound, never a synthetic mate/PV
            }
        }
        let original_alpha = alpha;
        let noisy_only = leaf == Leaf::StandPat;
        let mut best = -INF;
        if noisy_only {
            best = evaluate(p);
            if best >= beta {
                return Some((best, None));
            }
            alpha = alpha.max(best);
        }

        let mut best_move = None;
        let mut ordered = if self.order {
            Some(OrderedMoves::try_new(
                p,
                &moves,
                hint,
                &self.memory.as_ref().unwrap().ordering,
                ply,
                noisy_only,
                || self.interrupted(),
            )?)
        } else {
            None
        };
        let pv = beta - alpha > 1;
        let mut move_no = 0;
        let mut plain = moves.as_slice().iter().copied();
        loop {
            let mv = match &mut ordered {
                Some(iter) => iter.next(),
                None => plain.find(|&m| !noisy_only || tactical(p, m)),
            };
            let Some(mv) = mv else { break };

            if leaf == Leaf::Evade {
                self.stats.q_evasions += 1;
            }
            if horizon && mv.promoted().is_some() {
                self.stats.q_promotions += 1;
            }
            move_no += 1;
            let eligible = self.features.lmr && lmr_candidate(p, mv, depth, move_no, checked);
            let undo = p.make(mv);
            let r = if eligible {
                reduction(p, depth, move_no, pv)
            } else {
                0
            };
            let child_depth = depth.saturating_sub(1);
            let child = if r > 0 {
                self.stats.reductions += 1;
                let probe = self.node(p, child_depth - r, ply + 1, -alpha - 1, -alpha, false);
                match probe {
                    Some((s, _)) if -s > alpha || s.abs() >= MATE - MAX_PLY as i32 => {
                        self.stats.reduction_researches += 1;
                        self.node(p, child_depth, ply + 1, -beta, -alpha, false)
                    }
                    other => other,
                }
            } else if self.features.pvs && !horizon && best_move.is_some() && beta - alpha > 1 {
                self.stats.scouts += 1;
                let scout = self.node(p, child_depth, ply + 1, -alpha - 1, -alpha, horizon);
                match scout {
                    Some((s, _)) if -s > alpha && -s < beta => {
                        self.stats.pvs_researches += 1;
                        self.node(p, child_depth, ply + 1, -beta, -alpha, horizon)
                    }
                    other => other,
                }
            } else {
                self.node(p, child_depth, ply + 1, -beta, -alpha, horizon)
            };
            p.unmake(mv, undo); // On interruption too.
            let score = -child?.0;
            if score > best {
                best = score;
                best_move = Some(mv);
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                if self.null_floor.is_none() && self.order && !horizon && !tactical(p, mv) {
                    self.memory
                        .as_mut()
                        .unwrap()
                        .ordering
                        .cutoff(p.side_to_move(), mv, ply, depth);
                }
                break;
            }
        }
        if self.null_floor.is_none() && self.use_tt && !horizon {
            if let Some(mv) = best_move {
                let bound = if best <= original_alpha {
                    Bound::Upper
                } else if best >= beta {
                    Bound::Lower
                } else {
                    Bound::Exact
                };
                self.memory.as_mut().unwrap().tt.store(
                    p.key(),
                    depth,
                    ply,
                    score_safe,
                    self.limits.quiescence,
                    bound,
                    best,
                    mv,
                );
            }
        }
        Some((best, best_move))
    }
}

fn lmr_candidate(p: &Position, mv: Move, depth: u8, move_no: usize, in_check: bool) -> bool {
    depth >= 3 && move_no >= 4 && !in_check && !tactical(p, mv) && mv.flag() != crate::CASTLE
}
/// Post-move position. Protect checks and any pressure on the king's
/// neighbouring squares, including discovered attacks from a different piece.
fn reduction(p: &Position, depth: u8, move_no: usize, pv: bool) -> u8 {
    let side = p.side_to_move();
    if p.in_check(side) {
        return 0;
    }
    let king = p.bb[side as usize][crate::KING as usize].trailing_zeros() as u8;
    let mut zone = crate::attacks::king(king);
    let occ = p.occ[0] | p.occ[1];
    let mut pressure = false;
    while zone != 0 {
        if p.attacked(zone.trailing_zeros() as u8, side ^ 1, occ) {
            pressure = true;
            break;
        }
        zone &= zone - 1;
    }
    let base = 1u8 + u8::from(depth >= 5 && move_no >= 8);
    base.saturating_sub(u8::from(pv))
        .saturating_sub(u8::from(pressure))
}
fn null_eligible(p: &Position, depth: u8, checked: bool, alpha: i32, beta: i32) -> bool {
    if depth < 3
        || checked
        || beta - alpha != 1
        || beta.abs() >= MATE - MAX_PLY as i32
        || p.halfmove.saturating_add(depth as u32 + 3) >= 100
    {
        return false;
    }
    let us = p.side_to_move() as usize;
    let b = &p.bb[us];
    // Avoid pawn endings and thin zugzwang-prone endings; do not hand the
    // opponent a synthetic move if it has no pawn or other piece for mobility.
    let nonpawns =
        |c: usize| p.occ[c] & !(p.bb[c][crate::PAWN as usize] | p.bb[c][crate::KING as usize]);
    nonpawns(us).count_ones() >= 2
        && nonpawns(us ^ 1) != 0
        && b[crate::PAWN as usize] != 0
        && p.bb[us ^ 1][crate::PAWN as usize] != 0
}
fn null_cutoff(score: i32, beta: i32) -> bool {
    score >= beta && score.abs() < MATE - MAX_PLY as i32
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Leaf {
    Main,
    Static,
    StandPat,
    Evade,
}
/// Quiescence off means no quiescence search, not an unsafe variant of one.
fn q_mode(enabled: bool, checked: bool) -> Leaf {
    match (enabled, checked) {
        (false, _) => Leaf::Static,
        (true, true) => Leaf::Evade,
        (true, false) => Leaf::StandPat,
    }
}
fn tactical(p: &Position, mv: Move) -> bool {
    p.squares[mv.to() as usize] != EMPTY || mv.flag() == EN_PASSANT || mv.promoted().is_some()
}

fn terminal(p: &Position, moves: &MoveList, ply: usize) -> Option<i32> {
    moves.as_slice().is_empty().then(|| {
        if p.in_check(p.side_to_move()) {
            -MATE + ply as i32
        } else {
            0
        }
    })
}

/// Search without mutating the supplied board. `history` contains preceding
/// game position keys oldest first, excluding `p`. A draw with legal moves
/// retains a legal UCI move; only checkmate/stalemate produces no move.
pub fn search(
    p: &mut Position,
    history: &[u64],
    limits: Limits,
    stop: &AtomicBool,
) -> SearchResult {
    search_inner(
        p,
        history,
        limits,
        stop,
        None,
        false,
        false,
        Lane::default(),
    )
}

// Keeping the baseline API stack-only also allows independent A/B controls.
#[allow(clippy::too_many_arguments)]
fn search_inner(
    p: &mut Position,
    history: &[u64],
    limits: Limits,
    stop: &AtomicBool,
    memory: Option<&mut WorkerMemory>,
    use_tt: bool,
    order: bool,
    lane: Lane<'_>,
) -> SearchResult {
    #[cfg(test)]
    let _heap_guard = lane
        .shared
        .filter(|s| s.audit)
        .map(|_| stage6_tests::HeapGuard::start());
    let features = memory
        .as_ref()
        .map_or_else(SearchFeatures::default, |m| m.features);
    let mut ctx = Context {
        lane,
        null_floor: None,
        features,
        stats: SearchStats::default(),
        memory,
        use_tt,
        order,
        limits,
        stop,
        history,
        path: [0; MAX_PLY],
        nodes: 0,
    };
    // Resolve genuine terminals, even for a zero budget. Preparing a legal
    // fallback is administrative work, not a searched node.
    let moves = p.legal_moves();
    let mut result = SearchResult {
        best_move: moves.as_slice().first().copied(),
        score: 0,
        depth: 0,
        nodes: 0,
    };
    if let Some(score) = terminal(p, &moves, 0) {
        result.score = score;
        return result;
    }
    if ctx.drawn(p, 0) {
        return result;
    }

    for depth in 1..=limits.depth.min(64) {
        let Some((score, Some(mv))) = ctx.visit(p, depth, 0, -INF, INF) else {
            break;
        };
        // A clock/stop can fire while evaluating the final leaf or unwinding.
        // Equality to the node budget, unlike expiry, licenses the last node.
        if ctx.interrupted() {
            break;
        }
        result.best_move = Some(mv);
        result.score = score;
        result.depth = depth;
    }
    if result.depth > 0 && result.depth == limits.depth.min(64) {
        if let Some(shared) = lane.shared {
            shared.finished.store(true, Ordering::Relaxed);
        }
    }
    result.nodes = ctx.nodes;
    if let Some(m) = ctx.memory {
        m.stats = ctx.stats;
        #[cfg(test)]
        if lane.shared.is_some_and(|s| s.audit) {
            m.audited_nodes = ctx.nodes;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(stop: &AtomicBool) -> Context<'_> {
        Context {
            lane: Lane::default(),
            null_floor: None,
            features: SearchFeatures::default(),
            stats: SearchStats::default(),
            memory: None,
            use_tt: false,
            order: false,
            limits: Limits::default(),
            stop,
            history: &[],
            path: [0; MAX_PLY],
            nodes: 0,
        }
    }

    #[test]
    fn pvs_scout_fail_high_is_researched_and_matches_full_window() {
        let stop = AtomicBool::new(false);
        let mut p = Position::from_fen(crate::START).unwrap();
        let orig = p.clone();
        let limits = Limits {
            depth: 3,
            quiescence: false,
            ..Limits::default()
        };
        let baseline = search(&mut p, &[], limits, &stop);
        let mut m = SearchMemory::new(0);
        m.set_features(SearchFeatures {
            pvs: true,
            ..Default::default()
        });
        let advanced = m.search(&mut p, &[], limits, &stop, false, false);
        assert_eq!(
            (advanced.score, advanced.best_move),
            (baseline.score, baseline.best_move)
        );
        assert!(m.stats().scouts > 0 && m.stats().pvs_researches > 0);
        assert_eq!(p, orig);
    }
    #[test]
    fn check_extension_is_one_main_ply_and_uses_no_fake_score_at_ceiling() {
        let stop = AtomicBool::new(false);
        let mut p = Position::from_fen("4k3/8/8/8/8/8/8/K3R3 b - - 0 1").unwrap();
        let orig = p.clone();
        let mut c = ctx(&stop);
        c.limits.quiescence = false;
        let baseline = c.visit(&mut p, 1, 0, -INF, INF).unwrap();
        c.features.check_extension = true;
        assert_eq!(c.visit(&mut p, 0, 0, -INF, INF).unwrap(), baseline);
        assert_eq!(c.stats.check_extensions, 1);
        assert_eq!(c.visit(&mut p, 1, MAX_PLY, -INF, INF), None);
        assert_eq!(p, orig);
    }
    #[test]
    fn null_probe_guards_draw_boundary_mate_and_cancellation() {
        let stop = AtomicBool::new(false);
        let mut p = Position::from_fen(crate::START).unwrap();
        let orig = p.clone();
        let mut c = ctx(&stop);
        c.features.null_move = true;
        c.limits.quiescence = false;
        assert!(!null_eligible(&p, 3, true, -1, 0));
        assert!(!null_eligible(&p, 3, false, -INF, INF));
        assert!(!null_eligible(&p, 3, false, MATE - 3, MATE - 2));
        assert!(!null_cutoff(MATE - 1, 0));
        assert!(!null_eligible(
            &Position::from_fen("8/8/8/8/8/2k5/p7/K7 w - - 0 1").unwrap(),
            4,
            false,
            -1,
            0
        ));
        p.halfmove = 99;
        assert!(!null_eligible(&p, 4, false, -1, 0));
        p.halfmove = 0;
        assert_eq!(c.visit(&mut p, 3, 0, -1201, -1200), Some((-1200, None)));
        assert_eq!((c.stats.null_probes, c.stats.null_cutoffs), (1, 1));
        c.null_floor = Some(0);
        c.visit(&mut p, 3, 0, -1201, -1200).unwrap();
        assert_eq!(c.stats.null_probes, 1);
        let mut q = ctx(&stop);
        q.features.null_move = true;
        q.limits.nodes = Some(1);
        assert!(q.visit(&mut p, 3, 0, -1201, -1200).is_none());
        assert!(q.null_floor.is_none());
        assert_eq!(p, orig);
        let ep = Position::from_fen("7k/8/8/3pP3/8/8/8/K7 w - d6 0 91").unwrap();
        let mut pass = ep.after_null();
        assert!(ep.ep.is_some());
        assert!(pass.ep.is_none());
        assert_eq!(pass.key(), pass.compute_key());
        assert_eq!(pass.halfmove, 0);
        pass.halfmove = 10;
        let past = [pass.key(); 2];
        q.history = &past;
        q.path[..2].copy_from_slice(&past);
        q.null_floor = Some(2);
        assert!(!q.drawn(&pass, 2));
        q.null_floor = None;
        assert!(q.drawn(&pass, 2));
    }

    #[test]
    fn late_quiet_rules_shield_checks_and_king_zone_and_verify_improvements() {
        let sharp = Position::from_fen("4k3/8/8/8/8/8/8/K3R3 b - - 0 1").unwrap();
        let zone = Position::from_fen("4k3/8/8/8/8/8/8/K2R4 b - - 0 1").unwrap();
        let safe = Position::from_fen("4k3/8/8/8/8/8/8/KR6 b - - 0 1").unwrap();
        for (fen, mv, eligible) in [
            (crate::START, "g1f3", true),
            ("4k3/8/8/8/8/8/8/K3R3 b - - 0 1", "e8d8", false),
            ("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1", "e5d6", false),
            ("7k/8/8/8/8/3p4/4P3/K7 w - - 1 9", "e2d3", false),
            ("8/P7/7k/8/8/8/8/7K w - - 0 1", "a7a8n", false),
        ] {
            let mut q = Position::from_fen(fen).unwrap();
            let mv = *q
                .legal_moves()
                .as_slice()
                .iter()
                .find(|m| m.to_string() == mv)
                .unwrap();
            assert_eq!(lmr_candidate(&q, mv, 5, 6, q.in_check(q.side)), eligible);
            assert!(!lmr_candidate(&q, mv, 5, 1, false));
            assert!(!lmr_candidate(&q, mv, 2, 6, false));
        }
        assert_eq!(reduction(&sharp, 6, 9, false), 0);
        assert_eq!(reduction(&safe, 6, 9, false), 2);
        assert_eq!(reduction(&safe, 6, 9, true), 1);
        assert_eq!(reduction(&zone, 6, 9, false), 1);
        assert_eq!(reduction(&zone, 6, 9, true), 0);
        let stop = AtomicBool::new(false);
        let mut p = Position::from_fen(crate::START).unwrap();
        let orig = p.clone();
        let mut m = SearchMemory::new(0);
        m.set_features(SearchFeatures {
            pvs: true,
            lmr: true,
            ..Default::default()
        });
        let res = m.search(
            &mut p,
            &[],
            Limits {
                depth: 5,
                quiescence: false,
                ..Default::default()
            },
            &stop,
            false,
            false,
        );
        assert_eq!(res.depth, 5);
        assert_eq!(p, orig);
        assert!(m.stats().reductions > 0 && m.stats().reduction_researches > 0);
    }
    #[test]
    fn qsearch_counts_all_underpromotions_and_all_quiet_evasions_no_stand_pat() {
        let stop = AtomicBool::new(false);
        let mut c = ctx(&stop);
        let mut p = Position::from_fen("4k3/8/8/8/8/8/8/K3R3 b - - 0 1").unwrap();
        let n = p.legal_moves().as_slice().len() as u64;
        let (_, best) = c.visit(&mut p, 0, 0, -INF, INF).unwrap();
        assert!(best.is_some());
        assert_eq!(c.stats.q_evasions, n);
        assert_eq!(q_mode(true, true), Leaf::Evade);
        assert_eq!(q_mode(false, true), Leaf::Static);
        c.limits.quiescence = false;
        assert_eq!(c.visit(&mut p, 0, 0, -INF, INF), Some((evaluate(&p), None)));
        let mut mate = Position::from_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1").unwrap();
        assert_eq!(c.visit(&mut mate, 0, 4, -INF, INF), Some((-MATE + 4, None)));
        c.limits.quiescence = true;
        assert_eq!(c.visit(&mut mate, 0, 4, -INF, INF), Some((-MATE + 4, None)));
        let mut promote = Position::from_fen("8/P7/7k/8/8/8/8/7K w - - 0 1").unwrap();
        c.visit(&mut promote, 0, 0, -INF, INF).unwrap();
        assert_eq!(c.stats.q_promotions, 4);
    }
    #[test]
    fn quiet_promotion_and_en_passant_extend_the_horizon() {
        let stop = AtomicBool::new(false);
        for (fen, is_promotion) in [
            ("8/P7/7k/8/8/8/8/7K w - - 0 1", true),
            ("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1", false),
        ] {
            let mut p = Position::from_fen(fen).unwrap();
            let orig = p.clone();
            let static_score = evaluate(&p);
            let (score, mv) = ctx(&stop).visit(&mut p, 0, 0, -INF, INF).unwrap();
            let mv = mv.expect("a tactical continuation beats stand pat");
            assert!(score > static_score);
            assert_eq!(mv.promoted().is_some(), is_promotion);
            if !is_promotion {
                assert_eq!(mv.flag(), EN_PASSANT);
            }
            assert_eq!(p, orig);
        }
    }

    #[test]
    fn checked_qnode_searches_quiet_evasions_instead_of_standing_pat() {
        let stop = AtomicBool::new(false);
        let mut p = Position::from_fen("4k3/8/8/8/8/8/8/K3R3 b - - 0 1").unwrap();
        let orig = p.clone();
        let moves = p.legal_moves();
        assert!(p.in_check(p.side));
        assert!(moves.as_slice().iter().all(|&mv| !tactical(&p, mv)));
        let mut q = ctx(&stop);
        let (_, best) = q.visit(&mut p, 0, 0, -INF, INF).unwrap();
        assert!(moves.as_slice().contains(&best.unwrap()));
        assert_eq!(q.nodes, 1 + moves.as_slice().len() as u64);
        assert_eq!(p, orig);
        assert!(q.visit(&mut p, 0, MAX_PLY, -INF, INF).is_none());
        assert_eq!(p, orig);
    }

    #[test]
    fn cancellation_and_partial_iterations_preserve_root_and_last_completed_move() {
        let mut p = Position::from_fen(crate::START).unwrap();
        let orig = p.clone();
        let stop = AtomicBool::new(false);
        let limits = Limits {
            depth: 1,
            quiescence: false,
            ..Limits::default()
        };
        let full = search(&mut p, &[], limits, &stop);
        assert_eq!((full.depth, full.nodes), (1, 21));
        let cut = search(
            &mut p,
            &[],
            Limits {
                depth: 3,
                nodes: Some(25),
                ..limits
            },
            &stop,
        );
        assert_eq!(
            (cut.best_move, cut.score, cut.depth, cut.nodes),
            (full.best_move, full.score, 1, 25)
        );
        assert_eq!(p, orig);
        let on_budget = search(
            &mut p,
            &[],
            Limits {
                nodes: Some(full.nodes),
                ..limits
            },
            &stop,
        );
        assert_eq!(on_budget, full);
        let expired = search(
            &mut p,
            &[],
            Limits {
                deadline: Some(Instant::now()),
                ..limits
            },
            &stop,
        );
        assert_eq!((expired.depth, expired.nodes), (0, 0));
        stop.store(true, Ordering::Relaxed);
        let aborted = search(&mut p, &[], limits, &stop);
        assert_eq!((aborted.depth, aborted.nodes), (0, 0));
        assert!(p
            .legal_moves()
            .as_slice()
            .contains(&aborted.best_move.unwrap()));
        assert_eq!(p, orig);
    }

    #[test]
    fn threefold_needs_two_prior_occurrences_even_across_the_history_boundary() {
        let stop = AtomicBool::new(false);
        let mut q = ctx(&stop);
        let mut p = Position::from_fen("4k3/8/8/8/8/8/8/K3R3 b - - 10 10").unwrap();
        let key = p.key();
        let history = [key, 1, 2, 3];
        q.history = &history;
        q.path[..4].copy_from_slice(&[key, 1, 2, 3]);
        assert!(!q.drawn(&p, 0));
        assert!(q.drawn(&p, 4));
        // The older occurrence is beyond a hypothetical pawn move/capture.
        p.halfmove = 4;
        assert!(!q.drawn(&p, 4));
    }

    #[test]
    fn checkmate_precedes_rule_fifty_at_root_and_horizon() {
        let stop = AtomicBool::new(false);
        let mut p = Position::from_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 100 99").unwrap();
        let result = search(&mut p, &[], Limits::default(), &stop);
        assert_eq!((result.best_move, result.score), (None, -MATE));
        assert_eq!(
            ctx(&stop).visit(&mut p, 0, 3, -INF, INF),
            Some((-MATE + 3, None))
        );
    }
}

#[cfg(test)]
#[path = "stage6_tests.rs"]
mod stage6_tests;
