//! Root coverage and policy metadata. Bound::Screened is deliberately not
//! labelled a full-depth upper bound; reduced probes are approximate.
use cozy_chess::Move;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RootPolicy {
    #[default]
    Classic,
    Ranked,
    Review,
    Challenge,
}
impl RootPolicy {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "classic" => Some(Self::Classic),
            "ranked" => Some(Self::Ranked),
            "review" => Some(Self::Review),
            "challenge" => Some(Self::Challenge),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RootOptions {
    pub policy: RootPolicy,
    pub restrict: Option<Vec<Move>>,
    pub multipv: usize,
    pub trace: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Bound {
    Exact,
    Upper,
    Lower,
    Screened,
}
impl Bound {
    pub fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Upper => "upper",
            Self::Lower => "lower",
            Self::Screened => "screened",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Coverage {
    pub mv: Move,
    pub score: i32,
    pub bound: Bound,
    pub depth: u8,
    pub nodes: u64,
    pub probes: u8,
}

#[derive(Clone, Debug)]
pub struct RankedLine {
    pub score: i32,
    pub pv: Vec<Move>,
}
