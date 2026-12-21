//! Native Gibbs sweeps over dense and low-rank LD blocks.
mod dense;
mod funct;
mod point_normal;
#[cfg_attr(
    not(all(target_arch = "aarch64", target_endian = "little")),
    path = "word.rs"
)]
mod sdot;
mod sweep;

use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1,
    PyReadwriteArray2, PyUntypedArrayMethods,
};
use point_normal::Sweep;
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};

type State<'py> = (
    PyReadwriteArray1<'py, f64>,
    PyReadwriteArray1<'py, f64>,
    PyReadwriteArray1<'py, f64>,
);

#[derive(FromPyObject)]
enum Matrix<'py> {
    D32(PyReadonlyArray2<'py, f32>),
    D8(PyReadonlyArray2<'py, i8>, PyReadonlyArray1<'py, i64>),
    Lr8(
        PyReadonlyArray2<'py, i8>,
        f64,
        PyReadonlyArray1<'py, f32>,
        Vec<PyReadwriteArray1<'py, f64>>,
    ),
}

type Unpacked<'a> = (usize, Rows<'a>, Vec<&'a mut [f64]>);

impl Matrix<'_> {
    /// `spans_checked` skips the O(k) row-span scan for spans a bound plan
    /// already validated. Shapes are still checked, and a span changed later
    /// can only fail a bounds-checked slice, never read out of bounds.
    fn unpack(&mut self, c: usize, spans_checked: bool) -> PyResult<Unpacked<'_>> {
        let mut scores = Vec::new();
        let (k, rows) = match self {
            Matrix::D32(d) => {
                let k = d.shape()[0];
                if !d.is_c_contiguous() || k != d.shape()[1] {
                    return Err(PyValueError::new_err("invalid D32 matrix"));
                }
                (k, Rows::D32(d.as_slice()?))
            }
            Matrix::D8(d, bounds) => {
                let k = d.shape()[0];
                let spans = bounds.as_slice()?;
                if !d.is_c_contiguous()
                    || k != d.shape()[1]
                    || (!spans.is_empty()
                        && (spans.len() != 2 * k
                            || (!spans_checked
                                && spans
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .any(|&[lo, hi]| lo < 0 || lo > hi || hi as usize > k))))
                {
                    return Err(PyValueError::new_err("invalid D8 matrix or row spans"));
                }
                (k, Rows::D8(d.as_slice()?, spans))
            }
            Matrix::Lr8(u, scale, diag, states) => {
                let (k, rank) = (u.shape()[0], u.shape()[1]);
                if !u.is_c_contiguous()
                    || rank == 0
                    || !scale.is_finite()
                    || *scale <= 0.
                    || diag.len() != k
                    || states.len() != c
                    || states.iter().any(|s| s.len() != rank)
                {
                    return Err(PyValueError::new_err(
                        "invalid LR8 factors or score buffers",
                    ));
                }
                scores = states
                    .iter_mut()
                    .map(|s| s.as_slice_mut())
                    .collect::<Result<Vec<_>, _>>()?;
                (k, Rows::Lr8(u.as_slice()?, *scale, diag.as_slice()?))
            }
        };
        Ok((k, rows, scores))
    }
}

enum Rows<'a> {
    D32(&'a [f32]),
    D8(&'a [i8], &'a [i64]),
    Lr8(&'a [i8], f64, &'a [f32]),
}

struct Slot<'a> {
    beta: &'a mut [f64],
    rb: &'a mut [f64],
    means: &'a mut [f64],
    score: &'a mut [f64],
}

impl Slot<'_> {
    fn empty() -> Self {
        Slot {
            beta: &mut [],
            rb: &mut [],
            means: &mut [],
            score: &mut [],
        }
    }
}

/// At most four chains share a sweep, so a block's slots live on the stack.
struct Job<'a> {
    start: usize,
    rows: Rows<'a>,
    slots: [Slot<'a>; 4],
    n: &'a [f64],
    slab: &'a [f64],
    marginal: &'a [f64],
    counts: &'a mut [i64],
    variances: &'a mut [f64],
}

/// One chain's conditional draw at block-local variant `j`: `Some((new,
/// included))`, or `None` when the chain fails. Funct passes a closure.
pub(crate) trait Draw {
    fn draw(
        &mut self,
        chain: usize,
        j: usize,
        residual: f64,
        old: f64,
        mean: &mut f64,
    ) -> Option<(f64, i64)>;
}

impl<F: FnMut(usize, usize, f64, f64, &mut f64) -> Option<(f64, i64)>> Draw for F {
    #[inline(always)]
    fn draw(
        &mut self,
        chain: usize,
        j: usize,
        residual: f64,
        old: f64,
        mean: &mut f64,
    ) -> Option<(f64, i64)> {
        self(chain, j, residual, old, mean)
    }
}

/// The point-normal draw, forced inline into the row loops (LLVM kept the
/// equivalent closure out of line: a call per variant).
struct PointNormal<'a> {
    laws: [Option<point_normal::Conditionals<'a>>; 4],
    start: usize,
}

impl Draw for PointNormal<'_> {
    #[inline(always)]
    fn draw(
        &mut self,
        chain: usize,
        j: usize,
        residual: f64,
        old: f64,
        mean: &mut f64,
    ) -> Option<(f64, i64)> {
        self.laws[chain]
            .as_mut()?
            .draw(j, (self.start + j) as u64, residual, old, mean)
            .ok()
    }
}

// The samplers traverse the same LD rows. The callback owns the model's
// conditional probabilities, random stream and retained moments.
impl Rows<'_> {
    #[allow(clippy::too_many_arguments)]
    fn sweep<const GWFM_D8: bool>(
        &self,
        slots: &mut [Slot<'_>],
        marginal: &[f64],
        bits: u8,
        widen_d8: bool,
        resync: bool,
        counts: &mut [i64],
        variances: &mut [f64],
        draw: impl Draw,
    ) {
        counts.fill(0);
        match *self {
            Rows::D8(rows, spans) => dense::sweep::<_, GWFM_D8>(
                rows, slots, marginal, spans, widen_d8, resync, counts, variances, draw,
            ),
            Rows::D32(rows) => dense::sweep::<_, false>(
                rows,
                slots,
                marginal,
                &[],
                false,
                resync,
                counts,
                variances,
                draw,
            ),
            Rows::Lr8(codes, scale, diag) => {
                if bits == 8 {
                    sweep::lr8::<8>(
                        slots, marginal, codes, scale, diag, resync, counts, variances, draw,
                    );
                } else {
                    sweep::lr8::<16>(
                        slots, marginal, codes, scale, diag, resync, counts, variances, draw,
                    );
                }
            }
        }
    }
}

impl Job<'_> {
    fn run(mut self, settings: &[Sweep], bits: u8, widen_d8: bool) {
        let laws = std::array::from_fn(|c| {
            settings
                .get(c)
                .and_then(|s| s.conditionals(self.n, self.slab).ok())
        });
        let start = self.start;
        self.rows.sweep::<false>(
            &mut self.slots[..settings.len()],
            self.marginal,
            bits,
            widen_d8,
            settings[0].resync,
            self.counts,
            self.variances,
            PointNormal { laws, start },
        );
    }
}

fn take_block<'a, T>(s: &mut &'a mut [T], skip: usize, size: usize) -> &'a mut [T] {
    let (head, tail) = std::mem::take(s).split_at_mut(skip + size);
    *s = tail;
    &mut head[skip..]
}

/// A block bound to a plan: the arrays are held, so they outlive the plan,
/// and borrowed again through NumPy's borrow checker on every sweep.
enum Stored {
    D32(Py<PyArray2<f32>>),
    D8(Py<PyArray2<i8>>, Py<PyArray1<i64>>),
    Lr8(
        Py<PyArray2<i8>>,
        f64,
        Py<PyArray1<f32>>,
        Vec<Py<PyArray1<f64>>>,
    ),
}

impl Stored {
    fn new(matrix: &Matrix<'_>) -> Self {
        match matrix {
            Matrix::D32(d) => Stored::D32(d.as_unbound().clone_ref(d.py())),
            Matrix::D8(d, spans) => Stored::D8(
                d.as_unbound().clone_ref(d.py()),
                spans.as_unbound().clone_ref(d.py()),
            ),
            Matrix::Lr8(u, scale, diag, scores) => Stored::Lr8(
                u.as_unbound().clone_ref(u.py()),
                *scale,
                diag.as_unbound().clone_ref(u.py()),
                scores
                    .iter()
                    .map(|s| s.as_unbound().clone_ref(u.py()))
                    .collect(),
            ),
        }
    }

    /// The LR8 score buffers of the live chains, in `live` order.
    fn borrow<'py>(&self, py: Python<'py>, live: &[usize]) -> PyResult<Matrix<'py>> {
        Ok(match self {
            Stored::D32(d) => Matrix::D32(d.bind(py).try_readonly()?),
            Stored::D8(d, spans) => {
                Matrix::D8(d.bind(py).try_readonly()?, spans.bind(py).try_readonly()?)
            }
            Stored::Lr8(u, scale, diag, scores) => Matrix::Lr8(
                u.bind(py).try_readonly()?,
                *scale,
                diag.bind(py).try_readonly()?,
                live.iter()
                    .map(|&c| {
                        let score = scores.get(c).ok_or_else(|| {
                            PyValueError::new_err("live chain has no LR8 score buffer")
                        })?;
                        Ok(score.bind(py).try_readwrite()?)
                    })
                    .collect::<PyResult<_>>()?,
            ),
        })
    }
}

#[pyclass(frozen)]
struct BlockPlan {
    worker: Vec<usize>,
    workers: usize,
    pool: Option<ThreadPool>,
    bits: u8,
    widen_d8: bool,
    /// `(start, block)` in genomic order, validated once. Empty for funct
    /// plans, which pass their blocks to every chunk.
    blocks: Vec<(usize, Stored)>,
    /// Blocks per worker, to size each sweep's bins once.
    load: Vec<usize>,
}

#[pymethods]
impl BlockPlan {
    #[new]
    #[pyo3(signature = (workers, bits, widen_d8, worker, blocks=None))]
    fn new(
        workers: usize,
        bits: u8,
        widen_d8: bool,
        worker: Vec<usize>,
        blocks: Option<Vec<(usize, Matrix<'_>)>>,
    ) -> PyResult<Self> {
        if workers == 0
            || workers > worker.len()
            || worker.iter().any(|&i| i >= workers)
            || !matches!(bits, 8 | 16)
        {
            return Err(PyValueError::new_err(
                "invalid block schedule or projection precision",
            ));
        }
        let mut stored = Vec::new();
        if let Some(mut blocks) = blocks {
            if blocks.len() != worker.len() {
                return Err(PyValueError::new_err("inconsistent native block schedule"));
            }
            let mut offset = 0;
            for (start, matrix) in &mut blocks {
                let chains = match matrix {
                    Matrix::Lr8(.., scores) => scores.len(),
                    _ => 0,
                };
                let (k, ..) = matrix.unpack(chains, false)?;
                if k == 0 || *start < offset || (chains == 0 && matches!(matrix, Matrix::Lr8(..))) {
                    return Err(PyValueError::new_err(
                        "invalid or overlapping native blocks",
                    ));
                }
                offset = start
                    .checked_add(k)
                    .ok_or_else(|| PyValueError::new_err("block end overflow"))?;
                stored.push((*start, Stored::new(matrix)));
            }
        }
        let mut load = vec![0; workers];
        for &w in &worker {
            load[w] += 1;
        }
        let pool = if workers == 1 {
            None
        } else {
            Some(
                ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            )
        };
        Ok(Self {
            workers,
            worker,
            pool,
            bits,
            widen_d8,
            blocks: stored,
            load,
        })
    }

    /// One sweep of the bound blocks. `live[i]` names the bound chain whose
    /// LR8 score buffers belong to `states[i]` and `priors[i]`.
    #[allow(clippy::too_many_arguments)]
    fn sweep(
        &self,
        py: Python<'_>,
        live: Vec<usize>,
        n: PyReadonlyArray1<f64>,
        slab: PyReadonlyArray1<f64>,
        marginal: PyReadonlyArray1<f64>,
        mut states: Vec<State<'_>>,
        priors: Vec<(f64, f64, u64)>,
        jump: bool,
        resync: bool,
        keep: bool,
        mut counts: PyReadwriteArray2<i64>,
        mut variances: PyReadwriteArray2<f64>,
    ) -> PyResult<()> {
        let m = marginal.len();
        let c = states.len();
        let (n, slab, marginal) = (n.as_slice()?, slab.as_slice()?, marginal.as_slice()?);
        let result_shape = [self.blocks.len(), c];
        if self.blocks.len() != self.worker.len()
            || !(1..=4).contains(&c)
            || c != priors.len()
            || c != live.len()
            || states
                .iter()
                .any(|(b, r, mn)| b.len() != m || (r.len() != m && !r.is_empty()) || mn.len() != m)
            || (n.len() != 1 && n.len() != m)
            || (slab.len() != 1 && slab.len() != m)
            || counts.shape() != result_shape
            || variances.shape() != result_shape
            || !counts.is_c_contiguous()
            || !variances.is_c_contiguous()
        {
            return Err(PyValueError::new_err("inconsistent native sweep inputs"));
        }
        let mut held = self
            .blocks
            .iter()
            .map(|(_, block)| block.borrow(py, &live))
            .collect::<PyResult<Vec<_>>>()?;
        let outputs = counts
            .as_slice_mut()?
            .chunks_exact_mut(c)
            .zip(variances.as_slice_mut()?.chunks_exact_mut(c));
        let mut tails = states
            .iter_mut()
            .map(|(b, r, mn)| Ok((b.as_slice_mut()?, r.as_slice_mut()?, mn.as_slice_mut()?)))
            .collect::<PyResult<Vec<_>>>()?;
        let settings: Vec<_> = priors
            .into_iter()
            .map(|(p, lpo, key)| Sweep::new(p, lpo, resync, keep, jump, key))
            .collect();
        let mut bins: Vec<Vec<Job>> = self.load.iter().map(|&l| Vec::with_capacity(l)).collect();
        let mut offset = 0;
        for ((((start, _), matrix), (counts, variances)), &worker) in self
            .blocks
            .iter()
            .zip(&mut held)
            .zip(outputs)
            .zip(&self.worker)
        {
            let start = *start;
            // A reshaped array changes k, so the layout is checked again (O(1)).
            let (k, rows, scores) = matrix.unpack(c, true)?;
            let end = start
                .checked_add(k)
                .ok_or_else(|| PyValueError::new_err("block end overflow"))?;
            if k == 0 || start < offset || end > m {
                return Err(PyValueError::new_err(
                    "invalid or overlapping native blocks",
                ));
            }
            if !matches!(rows, Rows::Lr8(..)) && tails.iter().any(|(_, r, _)| r.is_empty()) {
                return Err(PyValueError::new_err(
                    "dense LD requires an R beta accumulator",
                ));
            }
            let mut scores = scores.into_iter();
            let mut slots: [Slot; 4] = std::array::from_fn(|_| Slot::empty());
            for ((b, r, mn), slot) in tails.iter_mut().zip(&mut slots) {
                *slot = Slot {
                    beta: take_block(b, start - offset, k),
                    rb: if r.is_empty() {
                        &mut []
                    } else {
                        take_block(r, start - offset, k)
                    },
                    means: take_block(mn, start - offset, k),
                    score: scores.next().unwrap_or(&mut []),
                };
            }
            bins[worker].push(Job {
                start,
                rows,
                slots,
                marginal: &marginal[start..end],
                n: if n.len() == 1 { n } else { &n[start..end] },
                slab: if slab.len() == 1 {
                    slab
                } else {
                    &slab[start..end]
                },
                counts,
                variances,
            });
            offset = end;
        }
        // Each job owns disjoint outputs. NumPy borrow guards outlive all workers.
        py.detach(|| {
            let run = |bin: Vec<Job<'_>>| {
                for j in bin {
                    j.run(&settings, self.bits, self.widen_d8);
                }
            };
            if let Some(pool) = &self.pool {
                pool.install(|| bins.into_par_iter().for_each(run));
            } else {
                bins.into_iter().for_each(run);
            }
        });
        Ok(())
    }
}

#[pymodule(gil_used = true)]
fn ldpred3_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("API_VERSION", 2)?;
    module.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    module.add(
        "INTEGER_KERNEL",
        sdot::kernel_name().map_err(PyValueError::new_err)?,
    )?;
    module.add_function(wrap_pyfunction!(funct::funct_chunk, module)?)?;
    module.add_class::<BlockPlan>()
}
