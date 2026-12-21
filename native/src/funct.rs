//! Fixed-prior chunks for LDpred3-funct. The chain driver refreshes p and
//! slab at chunk boundaries. Each block owns its seed and its h2 path.
use crate::{
    BlockPlan, Matrix, Rows, Slot,
    point_normal::{Draws, inclusion, sampler_ln, sampler_ln_1p},
    take_block,
};
use numpy::{PyReadonlyArray1, PyReadwriteArray1, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::{
    exceptions::{PyFloatingPointError, PyValueError},
    prelude::*,
};
use rayon::prelude::*;

type Block<'py> = (
    usize,
    usize,
    Matrix<'py>,
    Vec<PyReadwriteArray1<'py, f64>>,
    Vec<PyReadwriteArray2<'py, f32>>,
);
type Chain<'py> = (
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadwriteArray1<'py, f64>,
    PyReadwriteArray1<'py, f64>,
    PyReadwriteArray1<'py, f64>,
    PyReadwriteArray1<'py, f64>,
    PyReadonlyArray1<'py, u32>,
    PyReadwriteArray2<'py, f64>,
);

struct Slab {
    variance: f64,
    sd: f64,
    multiplier: f64,
    penalty: f64,
    quadratic: f64,
}

impl Slab {
    fn new(n: f64, v: f64) -> Result<Self, &'static str> {
        let nv = n * v;
        let variance = v / (1. + nv);
        let multiplier = n * variance;
        if !(v > 0. && nv.is_finite() && variance > 0. && multiplier.is_finite()) {
            return Err("degenerate funct slab conditional");
        }
        Ok(Self {
            variance,
            sd: variance.sqrt(),
            multiplier,
            penalty: 0.5 * sampler_ln_1p(nv),
            quadratic: (0.5 * n) * multiplier,
        })
    }
}

struct Summary<'a> {
    prior: &'a [f64],
    slab: &'a [f64],
    seed: u32,
    pip: &'a mut [f64],
    second: &'a mut [f64],
    trace: &'a mut [f32],
    h2: &'a mut [f64],
}

struct Job<'a> {
    rows: Rows<'a>,
    marginal: &'a [f64],
    n: f64,
    slots: Vec<Slot<'a>>,
    summaries: Vec<Summary<'a>>,
}

impl Job<'_> {
    #[allow(clippy::too_many_arguments)]
    fn run(
        mut self,
        plan: &BlockPlan,
        ns: usize,
        resync: bool,
        add_pip: bool,
        moments: bool,
        add_moments: bool,
    ) -> Result<(), &'static str> {
        let k = self.marginal.len();
        let mut odds = Vec::with_capacity(self.slots.len());
        let mut slabs = Vec::with_capacity(self.slots.len());
        for (slot, sums) in self.slots.iter_mut().zip(&mut self.summaries) {
            if !add_pip {
                sums.pip.fill(0.);
            }
            if moments && !add_moments {
                slot.means.fill(0.);
                sums.second.fill(0.);
            }
            let mut last = (f64::NAN, 0.);
            let mut log_odds = Vec::with_capacity(k);
            for &p in sums.prior {
                if p != last.0 {
                    if !(p > 0. && p < 1.) {
                        return Err("invalid funct inclusion prior");
                    }
                    last = (p, sampler_ln_1p(-p) - sampler_ln(p));
                }
                log_odds.push(last.1);
            }
            odds.push(log_odds);
            slabs.push(
                sums.slab
                    .iter()
                    .map(|&v| Slab::new(self.n, v))
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        let c = self.slots.len();
        let mut counts = [0; 4];
        let mut h2 = [0.; 4];
        for it in 0..ns {
            let draws: [Draws; 4] = std::array::from_fn(|ch| {
                Draws::for_chunk(self.summaries.get(ch).map_or(0, |s| s.seed), it)
            });
            self.rows.sweep::<false>(
                &mut self.slots,
                self.marginal,
                plan.bits,
                plan.widen_d8,
                resync && it == 0,
                &mut counts[..c],
                &mut h2[..c],
                |ch: usize, j: usize, residual: f64, _old: f64, mean_sum: &mut f64| {
                    let slab = &slabs[ch][if slabs[ch].len() == 1 { 0 } else { j }];
                    let mean = slab.multiplier * residual;
                    let p = inclusion(
                        odds[ch][j] + slab.penalty - slab.quadratic * residual * residual,
                    );
                    if !p.is_finite() {
                        return None;
                    }
                    let s = &mut self.summaries[ch];
                    s.pip[j] += p;
                    if moments {
                        *mean_sum += p * mean;
                        s.second[j] += p * (mean * mean + slab.variance);
                    }
                    if !s.trace.is_empty() {
                        s.trace[it * k + j] = p as f32;
                    }
                    let new = if draws[ch].uniform(j as u64) < p {
                        mean + draws[ch].normal(j as u64) * slab.sd
                    } else {
                        0.
                    };
                    Some((new, 0))
                },
            );
            for (ch, s) in self.summaries.iter_mut().enumerate() {
                if counts[ch] < 0 || !h2[ch].is_finite() {
                    return Err("non-finite funct sweep state");
                }
                s.h2[it] = h2[ch].clamp(0., 1e9);
            }
        }
        Ok(())
    }
}

// Take disjoint mutable block slices in genomic order. Paths and RNG seeds
// use the original source slot, including when blocks arrive out of order.
struct ChainBuffers<'a> {
    prior: &'a [f64],
    slab: &'a [f64],
    seeds: &'a [u32],
    beta: &'a mut [f64],
    pip: &'a mut [f64],
    means: &'a mut [f64],
    second: &'a mut [f64],
    paths: Vec<Option<&'a mut [f64]>>,
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(super) fn funct_chunk(
    py: Python<'_>,
    plan: &BlockPlan,
    mut blocks: Vec<Block<'_>>,
    marginal: PyReadonlyArray1<f64>,
    n: PyReadonlyArray1<f64>,
    mut chains: Vec<Chain<'_>>,
    ns: usize,
    resync: bool,
    add_pip: bool,
    moments: bool,
    add_moments: bool,
) -> PyResult<()> {
    let invalid = |s| PyValueError::new_err(s);
    let (marginal, n) = (marginal.as_slice()?, n.as_slice()?);
    let (m, c) = (marginal.len(), chains.len());
    if blocks.len() != plan.worker.len() || !(1..=4).contains(&c) || ns == 0 {
        return Err(invalid("invalid funct block, chain or sweep count"));
    }
    let mut buffers = Vec::with_capacity(c);
    for (prior, slab, beta, pip, means, second, seeds, h2) in &mut chains {
        let width = h2.shape()[1];
        if [
            prior.len(),
            beta.len(),
            pip.len(),
            means.len(),
            second.len(),
        ] != [m; 5]
            || (slab.len() != m && slab.len() != 1)
            || seeds.len() != n.len()
            || !h2.is_c_contiguous()
            || h2.shape()[0] != n.len()
            || width < ns
        {
            return Err(invalid("inconsistent funct chain arrays"));
        }
        buffers.push(ChainBuffers {
            prior: prior.as_slice()?,
            slab: slab.as_slice()?,
            seeds: seeds.as_slice()?,
            beta: beta.as_slice_mut()?,
            pip: pip.as_slice_mut()?,
            means: means.as_slice_mut()?,
            second: second.as_slice_mut()?,
            paths: h2
                .as_slice_mut()?
                .chunks_exact_mut(width)
                .map(Some)
                .collect(),
        });
    }
    let mut bins: Vec<Vec<Job>> = (0..plan.workers).map(|_| Vec::new()).collect();
    let mut offset = 0;
    for ((source, start, matrix, dense_states, traces), &worker) in
        blocks.iter_mut().zip(&plan.worker)
    {
        let (source, start) = (*source, *start);
        let (k, rows, scores) = matrix.unpack(c, false)?;
        let end = start
            .checked_add(k)
            .ok_or_else(|| invalid("funct block end overflow"))?;
        if k == 0
            || start < offset
            || end > m
            || source >= n.len()
            || !(n[source] > 0. && n[source].is_finite())
        {
            return Err(invalid("invalid or overlapping funct block"));
        }
        let lr = matches!(rows, Rows::Lr8(..));
        if dense_states.len() != if lr { 0 } else { c }
            || dense_states.iter().any(|s| s.len() != k)
            || (!traces.is_empty()
                && (traces.len() != c
                    || traces
                        .iter()
                        .any(|t| !t.is_c_contiguous() || t.shape()[0] < ns || t.shape()[1] != k)))
        {
            return Err(invalid("inconsistent funct block state or trace"));
        }
        let mut scores = scores.into_iter();
        let mut rb = dense_states.iter_mut();
        let mut traces = traces.iter_mut();
        let mut slots = Vec::with_capacity(c);
        let mut summaries = Vec::with_capacity(c);
        for chain in &mut buffers {
            let skip = start - offset;
            slots.push(Slot {
                beta: take_block(&mut chain.beta, skip, k),
                means: take_block(&mut chain.means, skip, k),
                rb: if lr {
                    &mut []
                } else {
                    rb.next().unwrap().as_slice_mut()?
                },
                score: scores.next().unwrap_or(&mut []),
            });
            summaries.push(Summary {
                prior: &chain.prior[start..end],
                slab: if chain.slab.len() == 1 {
                    chain.slab
                } else {
                    &chain.slab[start..end]
                },
                seed: chain.seeds[source],
                pip: take_block(&mut chain.pip, skip, k),
                second: take_block(&mut chain.second, skip, k),
                trace: match traces.next() {
                    Some(t) => t.as_slice_mut()?,
                    None => &mut [],
                },
                h2: chain.paths[source]
                    .take()
                    .ok_or_else(|| invalid("duplicate funct source slot"))?,
            });
        }
        bins[worker].push(Job {
            rows,
            marginal: &marginal[start..end],
            n: n[source],
            slots,
            summaries,
        });
        offset = end;
    }
    py.detach(|| {
        let run = |jobs: Vec<Job>| {
            jobs.into_iter()
                .try_for_each(|job| job.run(plan, ns, resync, add_pip, moments, add_moments))
        };
        if let Some(pool) = &plan.pool {
            pool.install(|| bins.into_par_iter().try_for_each(run))
        } else {
            bins.into_iter().try_for_each(run)
        }
    })
    .map_err(PyFloatingPointError::new_err)
}
