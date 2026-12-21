//! Block-floating 8- and 16-bit scores with a CPU-selected signed-word dot.
//! LD rows stay in their original signed-byte layout.
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
}

impl Kernel {
    fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => "avx2",
            #[cfg(target_arch = "x86_64")]
            Self::AvxVnni => "avx-vnni",
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vnni => "avx512-vnni",
        }
    }

    fn choose(request: &str) -> Result<Self, String> {
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = is_x86_feature_detected!("avx2");
            let candidates = [
                (
                    Self::Avx512Vnni,
                    avx2 && is_x86_feature_detected!("avx512f")
                        && is_x86_feature_detected!("avx512bw")
                        && is_x86_feature_detected!("avx512vnni"),
                ),
                (Self::AvxVnni, avx2 && is_x86_feature_detected!("avxvnni")),
                (Self::Avx2, avx2),
            ];
            for (kernel, supported) in candidates {
                if supported && (request == "auto" || request == kernel.name()) {
                    return Ok(kernel);
                }
            }
        }
        if matches!(request, "auto" | "scalar") {
            Ok(Self::Scalar)
        } else {
            Err(format!(
                "unavailable LR8 integer kernel {request:?} on this CPU"
            ))
        }
    }
}

fn selected() -> Result<Kernel, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    KERNEL
        .get_or_init(|| match std::env::var("LDPRED3_LR8_X86_KERNEL") {
            Ok(request) => Kernel::choose(&request),
            Err(std::env::VarError::NotPresent) => Kernel::choose("auto"),
            Err(err) => Err(err.to_string()),
        })
        .clone()
}

pub fn kernel_name() -> Result<&'static str, String> {
    selected().map(Kernel::name)
}

pub struct QuantizedScore<const BITS: u8> {
    values: Vec<i16>,
    peak: f64,
    step: f64,
    kernel: Kernel,
}

impl<const BITS: u8> Default for QuantizedScore<BITS> {
    fn default() -> Self {
        Self::new(selected().expect("kernel validated when the extension was loaded"))
    }
}

#[inline]
fn peak_abs(score: &[f64]) -> f64 {
    // The absolute bit patterns sort in numerical order, with infinities and
    // NaNs above every finite value. One final check also catches early NaNs.
    let bits = score
        .iter()
        .map(|x| x.to_bits() & (u64::MAX >> 1))
        .max()
        .unwrap_or(0);
    f64::from_bits(bits)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn scalar_dot(row: &[i8], values: &[i16]) -> i64 {
    row.iter()
        .zip(values)
        .map(|(&r, &v)| i64::from(r) * i64::from(v))
        .sum()
}

impl<const BITS: u8> QuantizedScore<BITS> {
    const LIMIT: f64 = if BITS == 16 { 32639. } else { 127. };
    fn new(kernel: Kernel) -> Self {
        Self {
            values: Vec::new(),
            peak: 0.,
            step: 0.,
            kernel,
        }
    }

    pub fn refresh(&mut self, score: &[f64]) -> bool {
        self.values.resize(score.len(), 0);
        #[cfg(target_arch = "x86_64")]
        let peak = if self.kernel != Kernel::Scalar {
            // Each x86 SIMD kernel requires AVX2, also used for the encoder.
            unsafe { x86::peak_avx2(score) }
        } else {
            peak_abs(score)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let peak = peak_abs(score);
        if !peak.is_finite() {
            return false;
        }
        self.peak = peak;
        self.step = peak / Self::LIMIT;
        if peak == 0. {
            self.values.fill(0);
            return true;
        }
        let gain = Self::LIMIT / peak;
        if !gain.is_finite() {
            for (q, &s) in self.values.iter_mut().zip(score) {
                *q = (s / peak * Self::LIMIT).round_ties_even() as i16;
            }
            return true;
        }
        #[cfg(target_arch = "x86_64")]
        if self.kernel != Kernel::Scalar {
            unsafe { x86::encode_avx2(score, gain, &mut self.values) };
            return true;
        }
        for (q, &s) in self.values.iter_mut().zip(score) {
            *q = (s * gain).round_ties_even() as i16;
        }
        true
    }

    pub fn dots<const C: usize>(row: &[i8], scores: &[Self; C]) -> [f64; C] {
        let values = scores.each_ref().map(|s| s.values.as_slice());
        assert!(values.iter().all(|s| s.len() == row.len()));
        let sums = match scores[0].kernel {
            Kernel::Scalar => {
                let mut sums = [0_i64; C];
                for (i, &code) in row.iter().enumerate() {
                    for c in 0..C {
                        sums[c] += i64::from(code) * i64::from(values[c][i]);
                    }
                }
                sums
            }
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::dot_avx2(row, values) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxVnni => unsafe { x86::dot_avx_vnni(row, values) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512Vnni => unsafe { x86::dot_avx512_vnni(row, values) },
        };
        std::array::from_fn(|c| {
            if scores[c].step < f64::MIN_POSITIVE {
                (sums[c] as f64 / Self::LIMIT) * scores[c].peak
            } else {
                sums[c] as f64 * scores[c].step
            }
        })
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) fn peak_avx2(score: &[f64]) -> f64 {
        super::peak_abs(score)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn encode_avx2(score: &[f64], gain: f64, out: &mut [i16]) {
        debug_assert_eq!(score.len(), out.len());
        let scale = _mm256_set1_pd(gain);
        let end = score.len() / 8 * 8;
        for i in (0..end).step_by(8) {
            // Both loads and the store cover exactly eight score components.
            unsafe {
                let p = score.as_ptr().add(i);
                let round = |x| {
                    _mm256_cvttpd_epi32(_mm256_round_pd::<
                        { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                    >(_mm256_mul_pd(x, scale)))
                };
                let q =
                    _mm_packs_epi32(round(_mm256_loadu_pd(p)), round(_mm256_loadu_pd(p.add(4))));
                _mm_storeu_si128(out.as_mut_ptr().add(i).cast(), q);
            }
        }
        for (q, &s) in out[end..].iter_mut().zip(&score[end..]) {
            *q = (s * gain).round_ties_even() as i16;
        }
    }

    // A vector of signed LD codes is widened once for the whole group.
    // Each i32 lane sees at most 512 products of magnitude 128*32639.
    macro_rules! group_dot {
        ($row:ident, $values:ident, $lanes:literal, $width:literal, $zero:ident, $load_row:expr, $load_score:ident, $mac:expr, $store:ident) => {{
            let mut total = [0_i64; C];
            for (chunk, codes) in $row.chunks(512 * $lanes).enumerate() {
                let base = chunk * 512 * $lanes;
                let mut acc = [$zero(); C];
                let end = codes.len() / $width * $width;
                // Feature detection and slice lengths were checked by the caller.
                for j in (0..end).step_by($width) {
                    unsafe {
                        let r = ($load_row)(codes.as_ptr().add(j));
                        for c in 0..C {
                            let q = $load_score($values[c].as_ptr().add(base + j).cast());
                            acc[c] = ($mac)(acc[c], r, q);
                        }
                    }
                }
                for c in 0..C {
                    let mut lanes = [0_i32; $lanes];
                    unsafe {
                        $store(lanes.as_mut_ptr().cast(), acc[c]);
                    }
                    total[c] += lanes.into_iter().map(i64::from).sum::<i64>();
                    total[c] += super::scalar_dot(
                        &codes[end..],
                        &$values[c][base + end..base + codes.len()],
                    );
                }
            }
            total
        }};
    }
    macro_rules! dot256 {
        ($row:ident, $values:ident, $mac:expr) => {
            group_dot!(
                $row,
                $values,
                8,
                16,
                _mm256_setzero_si256,
                |p: *const i8| _mm256_cvtepi8_epi16(_mm_loadu_si128(p.cast())),
                _mm256_loadu_si256,
                $mac,
                _mm256_storeu_si256
            )
        };
    }
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_avx2<const C: usize>(row: &[i8], values: [&[i16]; C]) -> [i64; C] {
        dot256!(row, values, |acc, r, s| _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(r, s)
        ))
    }
    #[target_feature(enable = "avx2,avxvnni")]
    pub(super) unsafe fn dot_avx_vnni<const C: usize>(row: &[i8], values: [&[i16]; C]) -> [i64; C] {
        dot256!(row, values, _mm256_dpwssd_avx_epi32)
    }
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_avx512_vnni<const C: usize>(
        row: &[i8],
        values: [&[i16]; C],
    ) -> [i64; C] {
        group_dot!(
            row,
            values,
            16,
            32,
            _mm512_setzero_si512,
            |p: *const i8| _mm512_cvtepi8_epi16(_mm256_loadu_si256(p.cast())),
            _mm512_loadu_si512,
            _mm512_dpwssd_epi32,
            _mm512_storeu_si512
        )
    }
}
