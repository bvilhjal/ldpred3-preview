//! Share a dense LD row across the chains that changed this coordinate.
use crate::{Draw, Slot};

#[inline(always)]
fn apply<T: Copy + Into<f64>, const FUSED: bool, const GWFM_D8: bool>(
    row: &[T],
    slots: &mut [Slot<'_>],
    deltas: [f64; 4],
    lo: usize,
) {
    let mut changed = slots
        .iter_mut()
        .zip(deltas)
        .filter(|(_, d)| *d != 0.)
        .map(|(s, d)| (&mut s.rb[lo..lo + row.len()], d));
    let Some((a, da)) = changed.next() else {
        return;
    };
    match (changed.next(), changed.next(), changed.next()) {
        (None, _, _) => {
            for (a, &x) in a.iter_mut().zip(row) {
                *a = accumulate::<FUSED>(decode::<GWFM_D8>(x.into()), da, *a);
            }
        }
        (Some((b, db)), None, _) => {
            for ((a, b), &x) in a.iter_mut().zip(b).zip(row) {
                let x = decode::<GWFM_D8>(x.into());
                *a = accumulate::<FUSED>(x, da, *a);
                *b = accumulate::<FUSED>(x, db, *b);
            }
        }
        (Some((b, db)), Some((c, dc)), None) => {
            for (((a, b), c), &x) in a.iter_mut().zip(b).zip(c).zip(row) {
                let x = decode::<GWFM_D8>(x.into());
                *a = accumulate::<FUSED>(x, da, *a);
                *b = accumulate::<FUSED>(x, db, *b);
                *c = accumulate::<FUSED>(x, dc, *c);
            }
        }
        (Some((b, db)), Some((c, dc)), Some((d, dd))) => {
            for ((((a, b), c), d), &x) in a.iter_mut().zip(b).zip(c).zip(d).zip(row) {
                let x = decode::<GWFM_D8>(x.into());
                *a = accumulate::<FUSED>(x, da, *a);
                *b = accumulate::<FUSED>(x, db, *b);
                *c = accumulate::<FUSED>(x, dc, *c);
                *d = accumulate::<FUSED>(x, dd, *d);
            }
        }
    }
}

// GWFM defines its represented D8 matrix by decoding each entry in float32.
#[inline(always)]
fn decode<const GWFM_D8: bool>(x: f64) -> f64 {
    if GWFM_D8 {
        f64::from((x as f32) * (1.0_f32 / 127.0))
    } else {
        x
    }
}

#[inline(always)]
fn accumulate<const FUSED: bool>(x: f64, delta: f64, prev: f64) -> f64 {
    if FUSED {
        x.mul_add(delta, prev)
    } else {
        x * delta + prev
    }
}

type ApplyRow<T> = fn(&[T], &mut [Slot<'_>], [f64; 4], usize);

fn row_kernel<T: Copy + Into<f64>, const GWFM_D8: bool>() -> ApplyRow<T> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return |row, slots, deltas, lo| unsafe { apply_fma::<T, GWFM_D8>(row, slots, deltas, lo) };
    }
    apply::<T, { cfg!(any(target_arch = "aarch64", target_feature = "fma")) }, GWFM_D8>
}

pub(super) trait DenseRow: Copy + Sync + Into<f64> {
    const SCALE: f64;
    fn floats<'a>(row: &'a [Self], scratch: &'a mut Vec<f32>) -> &'a [f32];
}
impl DenseRow for f32 {
    const SCALE: f64 = 1.;
    fn floats<'a>(row: &'a [Self], _: &'a mut Vec<f32>) -> &'a [f32] {
        row
    }
}
impl DenseRow for i8 {
    const SCALE: f64 = 1. / 127.;
    fn floats<'a>(row: &'a [Self], scratch: &'a mut Vec<f32>) -> &'a [f32] {
        scratch.clear();
        scratch.extend(row.iter().map(|&x| f32::from(x)));
        scratch
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sweep<T: DenseRow, const GWFM_D8: bool>(
    rows: &[T],
    slots: &mut [Slot<'_>],
    marginal: &[f64],
    spans: &[i64],
    widen: bool,
    resync: bool,
    counts: &mut [i64],
    variance: &mut [f64],
    mut draw: impl Draw,
) {
    let k = marginal.len();
    let mut scratch = Vec::new();
    let direct = row_kernel::<T, GWFM_D8>();
    let widened = row_kernel::<f32, GWFM_D8>();
    let scale = if GWFM_D8 { 1.0 } else { T::SCALE };
    let mut update = |j: usize, row: &[T], slots: &mut [Slot<'_>], deltas: [f64; 4]| {
        if deltas.iter().all(|&d| d == 0.) {
            return;
        }
        let (lo, hi) = if spans.is_empty() {
            (0, k)
        } else {
            (spans[2 * j] as usize, spans[2 * j + 1] as usize)
        };
        let row = &row[lo..hi];
        if widen {
            widened(T::floats(row, &mut scratch), slots, deltas, lo);
        } else {
            direct(row, slots, deltas, lo);
        }
    };
    if resync {
        for s in &mut *slots {
            s.rb.fill(0.);
        }
        for (j, row) in rows.chunks_exact(k).enumerate() {
            let mut deltas = [0.; 4];
            for (d, s) in deltas.iter_mut().zip(&*slots) {
                *d = s.beta[j] * scale;
            }
            update(j, row, slots, deltas);
        }
    }
    if let [s] = slots {
        // One chain: the same draws and arithmetic without the per-variant
        // delta array and chain loop. A failed chain stops drawing, as below.
        for (j, row) in rows.chunks_exact(k).enumerate() {
            let old = s.beta[j];
            let Some((new, included)) =
                draw.draw(0, j, marginal[j] - s.rb[j] + old, old, &mut s.means[j])
            else {
                counts[0] = -1;
                break;
            };
            counts[0] += included;
            let delta = (new - old) * scale;
            s.beta[j] = new;
            if delta != 0. {
                update(j, row, std::slice::from_mut(s), [delta, 0., 0., 0.]);
            }
        }
    } else {
        for (j, row) in rows.chunks_exact(k).enumerate() {
            let mut deltas = [0.; 4];
            for (c, s) in slots.iter_mut().enumerate() {
                if counts[c] < 0 {
                    continue;
                }
                let old = s.beta[j];
                if let Some((new, included)) =
                    draw.draw(c, j, marginal[j] - s.rb[j] + old, old, &mut s.means[j])
                {
                    counts[c] += included;
                    deltas[c] = (new - old) * scale;
                    s.beta[j] = new;
                } else {
                    counts[c] = -1;
                }
            }
            update(j, row, slots, deltas);
        }
    }
    for (v, s) in variance.iter_mut().zip(slots.iter()) {
        *v = s.beta.iter().zip(&*s.rb).map(|(&b, &rb)| b * rb).sum();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_fma<T: Copy + Into<f64>, const GWFM_D8: bool>(
    row: &[T],
    slots: &mut [Slot<'_>],
    deltas: [f64; 4],
    lo: usize,
) {
    apply::<T, true, GWFM_D8>(row, slots, deltas, lo);
}
