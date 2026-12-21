//! A block-floating score for approximate LR8 projections on AArch64.
//! The sampler keeps its score and updates in f64. After each change we
//! re-encode that score against a single scale chosen for the current block.
use std::{arch::aarch64::*, sync::OnceLock};

#[derive(Clone, Copy, PartialEq)]
enum Kernel {
    Neon,
    Sdot,
}

fn selected() -> Result<Kernel, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    KERNEL
        .get_or_init(|| {
            let sdot = std::arch::is_aarch64_feature_detected!("dotprod");
            match std::env::var("LDPRED3_LR8_ARM_KERNEL").as_deref() {
                Ok("neon") => Ok(Kernel::Neon),
                Ok("neon-sdot") if sdot => Ok(Kernel::Sdot),
                Ok("auto") | Err(std::env::VarError::NotPresent) => {
                    Ok(if sdot { Kernel::Sdot } else { Kernel::Neon })
                }
                value => Err(format!("unavailable LR8 Arm kernel {value:?} on this CPU")),
            }
        })
        .clone()
}

pub fn kernel_name() -> Result<&'static str, String> {
    selected().map(|k| {
        if k == Kernel::Sdot {
            "neon-sdot"
        } else {
            "neon"
        }
    })
}

const CHUNK: usize = 65536;

pub struct QuantizedScore<const BITS: u8> {
    kernel: Kernel,
    low: Vec<i8>,
    high: Vec<i8>,
    peak: f64,
    step: f64,
}

impl<const BITS: u8> Default for QuantizedScore<BITS> {
    fn default() -> Self {
        Self {
            kernel: selected().expect("validated Arm kernel"),
            low: Vec::new(),
            high: Vec::new(),
            peak: 0.,
            step: 0.,
        }
    }
}

fn peak_abs(score: &[f64]) -> f64 {
    let mut i = 0;
    // Full loads stop before len; vmax (rather than vmaxnm) propagates NaNs.
    unsafe {
        let zero = vdupq_n_f64(0.);
        let (mut a, mut b, mut c, mut d) = (zero, zero, zero, zero);
        while i + 8 <= score.len() {
            let p = score.as_ptr().add(i);
            a = vmaxq_f64(a, vabsq_f64(vld1q_f64(p)));
            b = vmaxq_f64(b, vabsq_f64(vld1q_f64(p.add(2))));
            c = vmaxq_f64(c, vabsq_f64(vld1q_f64(p.add(4))));
            d = vmaxq_f64(d, vabsq_f64(vld1q_f64(p.add(6))));
            i += 8;
        }
        let mut peak = vmaxvq_f64(vmaxq_f64(vmaxq_f64(a, b), vmaxq_f64(c, d)));
        if !peak.is_finite() {
            return peak;
        }
        for &s in &score[i..] {
            if !s.is_finite() {
                return s;
            }
            peak = peak.max(s.abs());
        }
        peak
    }
}

impl<const BITS: u8> QuantizedScore<BITS> {
    // At 32639 both signed byte planes fit after the low-byte carry.
    const LIMIT: i32 = if BITS == 16 { 32639 } else { 127 };
    pub fn refresh(&mut self, score: &[f64]) -> bool {
        let rank = score.len();
        self.low.resize(rank, 0);
        if BITS == 16 {
            self.high.resize(rank, 0);
        }
        self.peak = peak_abs(score);
        if !self.peak.is_finite() {
            return false;
        }
        self.step = self.peak / f64::from(Self::LIMIT);
        if self.peak == 0.0 {
            self.low.fill(0);
            self.high.fill(0);
            return true;
        }
        let gain = f64::from(Self::LIMIT) / self.peak;
        let mut i = 0;
        // |s * gain| <= LIMIT up to floating roundoff. Its nearest
        // integer fits every narrowing operation below. Read and write
        // only complete groups of eight; process any tail scalarly.
        if gain.is_finite() {
            unsafe {
                let factor = vdupq_n_f64(gain);
                while i + 8 <= rank {
                    let p = score.as_ptr().add(i);
                    let a = vcvtnq_s64_f64(vmulq_f64(vld1q_f64(p), factor));
                    let b = vcvtnq_s64_f64(vmulq_f64(vld1q_f64(p.add(2)), factor));
                    let c = vcvtnq_s64_f64(vmulq_f64(vld1q_f64(p.add(4)), factor));
                    let d = vcvtnq_s64_f64(vmulq_f64(vld1q_f64(p.add(6)), factor));
                    let ab = vmovn_high_s64(vmovn_s64(a), b);
                    let cd = vmovn_high_s64(vmovn_s64(c), d);
                    let q = vmovn_high_s32(vmovn_s32(ab), cd);
                    vst1_s8(self.low.as_mut_ptr().add(i), vmovn_s16(q));
                    if BITS == 16 {
                        let hi = vshrn_n_s16::<8>(vaddq_s16(q, vdupq_n_s16(128)));
                        vst1_s8(self.high.as_mut_ptr().add(i), hi);
                    }
                    i += 8;
                }
            }
        }
        for (j, &s) in score.iter().enumerate().skip(i) {
            let scaled = if gain.is_finite() {
                s * gain
            } else {
                s / self.peak * f64::from(Self::LIMIT)
            };
            let q = scaled.round_ties_even() as i32;
            self.low[j] = q as i8;
            if BITS == 16 {
                self.high[j] = ((q + 128) >> 8) as i8;
            }
        }
        true
    }

    pub fn dots<const C: usize>(row: &[i8], scores: &[Self; C]) -> [f64; C] {
        assert!(
            scores
                .iter()
                .all(|s| s.low.len() == row.len() && (BITS == 8 || s.high.len() == row.len()))
        );
        let total = match scores[0].kernel {
            Kernel::Sdot => unsafe { sdot(row, scores) },
            Kernel::Neon => widening(row, scores),
        };
        std::array::from_fn(|c| {
            if scores[c].step < f64::MIN_POSITIVE {
                total[c] as f64 / f64::from(Self::LIMIT) * scores[c].peak
            } else {
                total[c] as f64 * scores[c].step
            }
        })
    }
}

// One 16-byte LD load feeds every chain. Each signed byte plane remains
// within i32 even for a 65536-entry chunk; combine the two planes in i64.
macro_rules! group_dot {
    ($row:ident, $scores:ident, $mac:expr) => {{
        let mut total = [0_i64; C];
        for (chunk, codes) in $row.chunks(CHUNK).enumerate() {
            let base = chunk * CHUNK;
            let end = codes.len() / 16 * 16;
            unsafe {
                let mut low = [vdupq_n_s32(0); C];
                let mut high = [vdupq_n_s32(0); C];
                for i in (0..end).step_by(16) {
                    let row = vld1q_s8(codes.as_ptr().add(i));
                    for c in 0..C {
                        low[c] =
                            ($mac)(low[c], row, vld1q_s8($scores[c].low.as_ptr().add(base + i)));
                        if BITS == 16 {
                            high[c] = ($mac)(
                                high[c],
                                row,
                                vld1q_s8($scores[c].high.as_ptr().add(base + i)),
                            );
                        }
                    }
                }
                for c in 0..C {
                    total[c] += i64::from(vaddvq_s32(low[c]));
                    if BITS == 16 {
                        total[c] += 256 * i64::from(vaddvq_s32(high[c]));
                    }
                }
            }
            for (i, &q) in codes.iter().enumerate().skip(end) {
                for c in 0..C {
                    let lo = i64::from($scores[c].low[base + i]);
                    let hi = if BITS == 16 {
                        256 * i64::from($scores[c].high[base + i])
                    } else {
                        0
                    };
                    total[c] += i64::from(q) * (lo + hi);
                }
            }
        }
        total
    }};
}

#[target_feature(enable = "dotprod")]
unsafe fn sdot<const BITS: u8, const C: usize>(
    row: &[i8],
    scores: &[QuantizedScore<BITS>; C],
) -> [i64; C] {
    group_dot!(row, scores, vdotq_s32)
}

fn widening<const BITS: u8, const C: usize>(
    row: &[i8],
    scores: &[QuantizedScore<BITS>; C],
) -> [i64; C] {
    group_dot!(row, scores, |acc, r, s| {
        let lo = vmull_s8(vget_low_s8(r), vget_low_s8(s));
        vpadalq_s16(vpadalq_s16(acc, lo), vmull_high_s8(r, s))
    })
}
