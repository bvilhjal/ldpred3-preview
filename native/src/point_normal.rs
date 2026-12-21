//! Counter-keyed Gibbs draws shared by the dense and low-rank sweeps.
use std::f64::consts::{LOG2_E, TAU};

const GAMMA: u64 = 0x9E3779B97F4A7C15;
const NORMAL_DOMAIN: u64 = 0xD1B54A32D192ED03;
const TWO_M53: f64 = 1.0 / 9007199254740992.0;

// x86_64 Windows-GNU links MinGW's libm by default. The universal CRT gives
// the same exp, log, log1p and cos as the MSVC build. Every sampler's
// transcendental goes through these helpers; elsewhere they are Rust's own.
#[cfg(all(windows, target_env = "gnu", target_arch = "x86_64"))]
#[link(name = "ucrtbase", kind = "raw-dylib")]
unsafe extern "C" {
    #[link_name = "exp"]
    fn ucrt_exp(value: f64) -> f64;
    #[link_name = "log"]
    fn ucrt_log(value: f64) -> f64;
    #[link_name = "log1p"]
    fn ucrt_log1p(value: f64) -> f64;
    #[link_name = "cos"]
    fn ucrt_cos(value: f64) -> f64;
}

macro_rules! sampler_math {
    ($($name:ident: $ucrt:ident, $method:ident;)*) => {$(
        #[inline(always)]
        pub(crate) fn $name(value: f64) -> f64 {
            #[cfg(all(windows, target_env = "gnu", target_arch = "x86_64"))]
            {
                unsafe { $ucrt(value) }
            }
            #[cfg(not(all(windows, target_env = "gnu", target_arch = "x86_64")))]
            {
                value.$method()
            }
        }
    )*};
}

sampler_math! {
    sampler_exp: ucrt_exp, exp;
    sampler_ln: ucrt_log, ln;
    sampler_ln_1p: ucrt_log1p, ln_1p;
    sampler_cos: ucrt_cos, cos;
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

#[inline]
fn bits53(key: u64, counter: u64) -> f64 {
    (mix64(key.wrapping_add(counter.wrapping_mul(GAMMA))) >> 11) as f64
}

#[inline]
fn normal(normal_key: u64, variant: u64) -> f64 {
    let counter = variant.wrapping_mul(2).wrapping_add(1);
    let u1 = (bits53(normal_key, counter) + 1.0) * TWO_M53;
    let u2 = bits53(normal_key, counter.wrapping_add(1)) * TWO_M53;
    let angle = TAU * u2;
    (-2.0 * sampler_ln(u1)).sqrt() * sampler_cos(angle)
}

/// Funct assigns each block a fresh seed for a fixed-prior chunk.
pub(super) struct Draws {
    key: u64,
    normal_key: u64,
}

impl Draws {
    pub(super) fn new(key: u64) -> Self {
        Self {
            key,
            normal_key: mix64(key ^ NORMAL_DOMAIN),
        }
    }
    pub(super) fn for_chunk(seed: u32, sweep: usize) -> Self {
        Self::new(mix64(u64::from(seed).wrapping_add(
            (sweep as u64 + 1).wrapping_mul(0x94D049BB133111EB),
        )))
    }
    #[inline]
    pub(super) fn uniform(&self, variant: u64) -> f64 {
        bits53(self.key, variant.wrapping_add(1)) * TWO_M53
    }
    #[inline]
    pub(super) fn normal(&self, variant: u64) -> f64 {
        normal(self.normal_key, variant)
    }
}

#[inline]
pub(super) fn inclusion(log_odds: f64) -> f64 {
    if log_odds >= 0.0 {
        let e = sampler_exp(-log_odds);
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + sampler_exp(log_odds))
    }
}

#[inline]
fn certainly_null(log_odds: f64, uniform: f64) -> bool {
    // Same conservative exponent-only bound as _certainly_null in Numba.
    if log_odds > 2.0 {
        let power = ((log_odds * LOG2_E).min(1023.0) as u64) - 1;
        uniform >= f64::from_bits((1023 - power) << 52)
    } else {
        false
    }
}

struct Posterior {
    pv: f64,
    sd: f64,
    npv: f64,
    prior_and_half_log: f64,
}

impl Posterior {
    fn new(n: f64, c1: f64, log_prior_odds: f64) -> Result<Self, &'static str> {
        let nc1 = n * c1;
        let pv = c1 / (nc1 + 1.0);
        if !(n > 0.0 && nc1.is_finite() && pv > 0.0 && pv.is_finite())
            || log_prior_odds.is_nan()
            || log_prior_odds == f64::INFINITY
        {
            return Err("invalid point-normal posterior scalars");
        }
        Ok(Self {
            pv,
            sd: pv.sqrt(),
            npv: n * pv,
            prior_and_half_log: log_prior_odds + 0.5 * sampler_ln_1p(nc1),
        })
    }
}

pub struct Sweep {
    c1: f64,
    log_prior_odds: f64,
    pub resync: bool,
    keep_mean: bool,
    allow_jump_sign: bool,
    draws: Draws,
}

impl Sweep {
    pub fn new(
        c1: f64,
        log_prior_odds: f64,
        resync: bool,
        keep_mean: bool,
        allow_jump_sign: bool,
        key: u64,
    ) -> Self {
        Self {
            c1,
            log_prior_odds,
            resync,
            keep_mean,
            allow_jump_sign,
            draws: Draws::new(key),
        }
    }

    /// N and the slab multiplier can each be shared or per variant.
    pub fn conditionals<'a>(
        &'a self,
        n: &'a [f64],
        slab: &'a [f64],
    ) -> Result<Conditionals<'a>, &'static str> {
        let last = (n[0], slab[0]);
        let posterior = Posterior::new(last.0, self.c1 * last.1, self.log_prior_odds)?;
        Ok(Conditionals {
            sweep: self,
            varying: n.len() > 1 || slab.len() > 1,
            n,
            slab,
            last,
            posterior,
        })
    }
}

pub struct Conditionals<'a> {
    sweep: &'a Sweep,
    /// Decided once per block, as Numba's n_const and slab_uniform are.
    varying: bool,
    n: &'a [f64],
    slab: &'a [f64],
    last: (f64, f64),
    posterior: Posterior,
}

impl Conditionals<'_> {
    #[inline(always)]
    pub fn draw(
        &mut self,
        local: usize,
        variant: u64,
        residual: f64,
        old: f64,
        means: &mut f64,
    ) -> Result<(f64, i64), &'static str> {
        if self.varying {
            let pair = (
                self.n[if self.n.len() == 1 { 0 } else { local }],
                self.slab[if self.slab.len() == 1 { 0 } else { local }],
            );
            if pair != self.last {
                self.posterior =
                    Posterior::new(pair.0, self.sweep.c1 * pair.1, self.sweep.log_prior_odds)?;
                self.last = pair;
            }
        }
        let posterior = &self.posterior;
        let mean = posterior.npv * residual;
        let log_odds = posterior.prior_and_half_log - 0.5 * mean * mean / posterior.pv;
        let u = self.sweep.draws.uniform(variant);
        if !self.sweep.keep_mean && certainly_null(log_odds, u) {
            return Ok((0.0, 0));
        }
        // A non-finite residual never passes certainly_null. Fail the chain, as
        // the funct and gwfm conditionals do, rather than draw a silent zero.
        if !residual.is_finite() {
            return Err("non-finite point-normal residual");
        }
        let probability = inclusion(log_odds);
        if self.sweep.keep_mean {
            *means += probability * mean;
        }
        if u < probability {
            let next = mean + self.sweep.draws.normal(variant) * posterior.sd;
            if self.sweep.allow_jump_sign || old == 0. || next == 0. || (old > 0.) == (next > 0.) {
                return Ok((next, 1));
            }
        }
        Ok((0.0, 0))
    }
}
