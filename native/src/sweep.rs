//! Lockstep over one LR8 block. A shared factor row meets up to four private scores.
use crate::{Draw, Slot, sdot::QuantizedScore};

#[allow(clippy::too_many_arguments)]
pub(super) fn lr8<const BITS: u8>(
    slots: &mut [Slot<'_>],
    marginal: &[f64],
    codes: &[i8],
    scale: f64,
    diag: &[f32],
    resync: bool,
    counts: &mut [i64],
    variance: &mut [f64],
    draw: impl Draw,
) {
    match slots.len() {
        1 => grouped::<BITS, 1>(
            slots, marginal, codes, scale, diag, resync, counts, variance, draw,
        ),
        2 => grouped::<BITS, 2>(
            slots, marginal, codes, scale, diag, resync, counts, variance, draw,
        ),
        3 => grouped::<BITS, 3>(
            slots, marginal, codes, scale, diag, resync, counts, variance, draw,
        ),
        4 => grouped::<BITS, 4>(
            slots, marginal, codes, scale, diag, resync, counts, variance, draw,
        ),
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn grouped<const BITS: u8, const C: usize>(
    slots: &mut [Slot<'_>],
    marginal: &[f64],
    codes: &[i8],
    scale: f64,
    diag: &[f32],
    resync: bool,
    counts: &mut [i64],
    variance: &mut [f64],
    mut draw: impl Draw,
) {
    let rank = slots[0].score.len();
    if resync {
        for s in &mut *slots {
            s.score.fill(0.);
        }
        for (j, row) in codes.chunks_exact(rank).enumerate() {
            for s in &mut *slots {
                let step = scale * s.beta[j];
                if step != 0. {
                    for (v, &q) in s.score.iter_mut().zip(row) {
                        *v += f64::from(q) * step;
                    }
                }
            }
        }
    }
    let mut quant: [QuantizedScore<BITS>; C] = std::array::from_fn(|_| QuantizedScore::default());
    for c in 0..C {
        if !quant[c].refresh(slots[c].score) {
            counts[c] = -1;
        }
    }
    for (j, row) in codes.chunks_exact(rank).enumerate() {
        let dots = QuantizedScore::dots(row, &quant);
        for c in 0..C {
            if counts[c] < 0 {
                continue;
            }
            let s = &mut slots[c];
            let old = s.beta[j];
            let fitted = dots[c] * scale + f64::from(diag[j]) * old;
            if let Some((new, included)) =
                draw.draw(c, j, marginal[j] - fitted + old, old, &mut s.means[j])
            {
                counts[c] += included;
                if new != old {
                    let step = scale * (new - old);
                    for (v, &q) in s.score.iter_mut().zip(row) {
                        *v += f64::from(q) * step;
                    }
                    if !quant[c].refresh(s.score) {
                        counts[c] = -1;
                    }
                    s.beta[j] = new;
                }
            } else {
                counts[c] = -1;
            }
        }
    }
    for (v, s) in variance.iter_mut().zip(slots.iter()) {
        let ss = s.score.iter().map(|x| x * x).sum();
        *v = diag
            .iter()
            .zip(&*s.beta)
            .fold(ss, |v, (&d, &b)| v + f64::from(d) * b * b);
    }
}
