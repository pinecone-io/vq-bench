//! CAST(ALLOC, bits): one 1-D codebook per coordinate, integer bit widths allocated by variance
//! -
//! Fit: greedy allocation of round(bits * d) bits over the coordinate variances^power (Brandt's
//!      rule by default), then a codebook per coded coordinate
//! Model: input dim d, the per-coordinate widths b_j (0 = dropped), then the levels (kmeans) or
//!        sigmas (normal), then one rotation R_w per width group when `rotate` is on
//! Code for vector x: a b_j-bit level for each coordinate with b_j >= 1, then a factor f when
//!        `rescale` is on
//! Apply: x --> x - codeword             (residual for the next stage)
//! Reconstruct: y --> codeword + y       (dropped coordinates reconstruct as 0)
//! Score: s --> f * sum_j (q R)_j * level_j(code) + s
//!
//! codeword = f * level(code) R^T, where f = 1 unless `rescale` and R = I unless `rotate`.
//! `rotate` turns each group of equal-width coordinates by its own seeded random rotation
//! before rounding. `rescale` (normal codebook only) searches a fixed grid of gains g per
//! vector, rounds g * x / rms(x / sigma), keeps the levels at the smallest angle to x, and
//! stores f = |x|^2 / <x, level> so that <x, codeword> = |x|^2 (TieredQ's per-row factor).
//!
//! Assumes a centered, decorrelated input: compose `center` and `pca_rotate` in front
//! (Brandt, "Transform coding for fast approximate nearest neighbor search", CVPR 2010).

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

use crate::coding::{MixedLayout, PackedLut};
use crate::{codebooks, coding, math, Primitive};

/// The 1-D codebook a coded coordinate gets: Lloyd k-means learned on that coordinate
/// (Brandt), or the fixed Lloyd-Max N(0,1) grid scaled by the coordinate's sigma.
#[derive(Clone, Copy)]
pub enum AllocCodebook {
    Kmeans,
    Normal,
}

/// The distortion model the greedy allocation spends bits against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AllocRule {
    /// Brandt's Algorithm 1: H(i) = log2 sigma_i, each bit to argmax H, then H(i) -= 1.
    /// Equivalently greedy on the high-rate model `sigma^2 4^-b`.
    Brandt,
    /// Greedy on the exact N(0,1) Lloyd-Max distortion drops (`LM_GAIN`) scaled by
    /// `sigma^2`: the optimal allocation when every coordinate is Gaussian.
    Normal,
}

/// Per-coordinate scalar rounder: `bits` average bits per input dim, spent as integer
/// widths in `0..=max_bits` per coordinate, each coded coordinate with its own codebook.
pub struct CastAlloc {
    bits: f32,
    max_bits: u8,
    codebook: AllocCodebook,
    rule: AllocRule,
    power: f32,
    rotation_seed: Option<u64>,
    rescale: bool,
}

/// Cap on Lloyd-Max iterations per 1-D codebook (each is one pass over sorted data).
const ITERS: usize = 200;

/// Distortion drop of the N(0,1) Lloyd-Max quantizer from `b` to `b + 1` bits, from the
/// `codebooks` tables. The high-rate model `4^-b` overstates the first bits (the 1-bit
/// quantizer leaves 0.363, not 0.25) and understates later ones (`D(b) 4^b` rises to 2.70).
const LM_GAIN: [f32; 8] = [
    6.3662e-1, 2.4590e-1, 8.2934e-2, 2.5047e-2, 6.9963e-3, 1.8604e-3, 4.8076e-4, 1.2229e-4,
];

/// `rescale` gains: `GAIN_POINTS` log-spaced points over `2^-GAIN_OCTAVES..=2^GAIN_OCTAVES`.
const GAIN_POINTS: usize = 49;
const GAIN_OCTAVES: f64 = 1.0;
/// Coarse grid points (stride 7 across 0..=48) followed by `FINE_RADIUS` neighbors
/// on either side of the coarse winner (TieredQ's coarse-to-fine pass).
const COARSE_POINTS: [usize; 8] = [0, 7, 14, 21, 28, 35, 42, 48];
const FINE_RADIUS: usize = 3;
/// `|<x, level>|` at or below which a vector's factor is 0 rather than a blow-up.
const MIN_DOT: f64 = 1e-12;

/// Greedy integer allocation of `budget` bits over `weights` (the coordinate variances,
/// raised to the allocation power): each bit goes to the coordinate with the largest
/// marginal gain under `rule`, capped at `max_bits`.
/// `Brandt`: gain `w_j 4^-b_j` (its argmax is Brandt's argmax of `log2 s_j - b_j` at w = s^2).
/// `Normal`: gain `w_j LM_GAIN[b_j]`; these fall with `b`, so the greedy is the exact
/// minimum of `sum_j w_j D_LM(b_j)`.
/// Stops early only when no coordinate can still gain (all capped or zero-weight).
fn allocate(weights: &[f32], budget: usize, max_bits: u8, rule: AllocRule) -> Vec<u8> {
    let gain = |w: f32, b: u8| match rule {
        AllocRule::Brandt => w * 0.25f32.powi(b as i32),
        AllocRule::Normal => w * LM_GAIN[b as usize],
    };
    let mut bits = vec![0u8; weights.len()];
    for _ in 0..budget {
        let best = weights
            .iter()
            .zip(&bits)
            .enumerate()
            .filter(|(_, (&w, &b))| b < max_bits && w > 0.0)
            .map(|(j, (&w, &b))| (j, gain(w, b)))
            .fold(None, |acc: Option<(usize, f32)>, (j, g)| match acc {
                Some((_, best)) if best >= g => acc,
                _ => Some((j, g)),
            });
        match best {
            Some((j, _)) => bits[j] += 1,
            None => break,
        }
    }
    bits
}

/// Per-coordinate second moment: the input is centered, and a dropped coordinate
/// reconstructs as 0, so this is exactly its distortion at zero bits.
fn second_moments(vectors: ArrayView2<f32>) -> Vec<f32> {
    let n = vectors.nrows() as f32;
    vectors.columns().into_iter().map(|c| c.dot(&c) / n).collect()
}

/// Each width group `(width, its coordinates)`, ascending width: the blocks `rotate` mixes.
fn groups(widths: &[u8]) -> Vec<(u8, Vec<usize>)> {
    let mut present: Vec<u8> = widths.iter().copied().filter(|&b| b > 0).collect();
    present.sort_unstable();
    present.dedup();
    present
        .into_iter()
        .map(|w| (w, (0..widths.len()).filter(|&j| widths[j] == w).collect()))
        .collect()
}

/// Turn each width group of `x`'s columns by its rotation, or by its transpose (`inverse`).
fn rotate_groups(rotations: &[Array2<f32>], widths: &[u8], x: &mut Array2<f32>, inverse: bool) {
    for ((_, cols), r) in groups(widths).iter().zip(rotations) {
        let block = x.select(Axis(1), cols);
        let r = if inverse { r.t() } else { r.view() };
        let turned = math::matmul(block.view(), r);
        for (k, &j) in cols.iter().enumerate() {
            x.column_mut(j).assign(&turned.column(k));
        }
    }
}

/// The gain at grid point `p`.
fn gain(p: usize) -> f64 {
    2f64.powf(GAIN_OCTAVES * (2.0 * p as f64 / (GAIN_POINTS - 1) as f64 - 1.0))
}

/// Exact O(1) monotone bucket index + L1-resident approximate level LUT for 5-8 bit tiers,
/// matching TieredQ's `QuantizeBucketTable` (keeps 7-8 bit tiers discrete during grid search).
struct BucketTable {
    thresholds: Vec<f32>,
    approx_levels: Vec<f32>,
    lo: [u16; Self::NUM_BUCKETS],
    hi: [u16; Self::NUM_BUCKETS],
    x_min: f32,
    x_max: f32,
    inv_step: f32,
    approx_inv_step: f32,
    max_code: usize,
}

impl BucketTable {
    const NUM_BUCKETS: usize = 1024;
    const APPROX_SIZE: usize = 2048;

    fn new(levels: &[f32], thresholds: Vec<f32>) -> Self {
        let max_code = thresholds.len();
        let x_min = thresholds[0];
        let x_max = thresholds[max_code - 1];
        let span = x_max - x_min;
        let inv_step = (Self::NUM_BUCKETS - 1) as f32 / span;
        let d_inv = f64::from(inv_step);
        let mut lo = [0u16; Self::NUM_BUCKETS];
        let mut hi = [0u16; Self::NUM_BUCKETS];
        for k in 0..Self::NUM_BUCKETS {
            let b_lo = (f64::from(x_min) + (k as f64 - 0.02) / d_inv) as f32;
            let b_hi = (f64::from(x_min) + (k as f64 + 1.02) / d_inv) as f32;
            lo[k] = if k == 0 { 0 } else { thresholds.partition_point(|&t| t < b_lo) as u16 };
            hi[k] = if k + 1 == Self::NUM_BUCKETS {
                max_code as u16
            } else {
                thresholds.partition_point(|&t| t < b_hi) as u16
            };
        }
        let approx_inv_step = (Self::APPROX_SIZE - 2) as f32 / span;
        let a_inv = f64::from(approx_inv_step);
        let mut approx_levels = vec![0.0f32; Self::APPROX_SIZE];
        approx_levels[0] = levels[0];
        approx_levels[Self::APPROX_SIZE - 1] = levels[max_code];
        for (k, slot) in approx_levels[1..Self::APPROX_SIZE - 1].iter_mut().enumerate() {
            let x_mid = (f64::from(x_min) + (k as f64 + 0.5) / a_inv) as f32;
            let code = thresholds.partition_point(|&t| t < x_mid);
            *slot = levels[code];
        }
        Self { thresholds, approx_levels, lo, hi, x_min, x_max, inv_step, approx_inv_step, max_code }
    }

    #[inline]
    fn quantize_exact(&self, value: f32) -> usize {
        if value <= self.x_min || value.is_nan() { return 0; }
        if value > self.x_max { return self.max_code; }
        let idx = (((value - self.x_min) * self.inv_step) as usize).min(Self::NUM_BUCKETS - 1);
        let mut code = self.lo[idx] as usize;
        let end = self.hi[idx] as usize;
        while code < end && value > self.thresholds[code] {
            code += 1;
        }
        code
    }
}

/// Precomputed per-batch tier geometry and codebooks for fast 8-wide gain search.
struct RescalePlan {
    coded: Vec<usize>,
    sigma: Vec<f32>,
    inv_sigma: Vec<f32>,
    sigma_sq: Vec<f32>,
    widths: Vec<u8>,
    tier1: Vec<usize>,
    tier2: Vec<usize>,
    tier3: Vec<usize>,
    tier4: Vec<usize>,
    wide: Vec<(u8, Vec<usize>)>,
    levels: Vec<Vec<f32>>,
    thresholds: Vec<Vec<f32>>,
    buckets: Vec<Option<BucketTable>>,
    gains: [f64; GAIN_POINTS],
}

impl RescalePlan {
    fn new(fitted: &Fitted, max_bits: u8) -> Self {
        let coded = fitted.coded();
        let sigma = fitted.table.to_vec();
        let inv_sigma: Vec<f32> = sigma.iter().map(|&s| if s > 0.0 { 1.0 / s } else { 0.0 }).collect();
        let sigma_sq: Vec<f32> = sigma.iter().map(|&s| s * s).collect();
        let widths: Vec<u8> = coded.iter().map(|&j| fitted.widths[j]).collect();
        let mut by_width: Vec<Vec<usize>> = vec![Vec::new(); max_bits as usize + 1];
        for (c, &b) in widths.iter().enumerate() {
            by_width[b as usize].push(c);
        }
        let mut levels = vec![Vec::new(); max_bits as usize + 1];
        let mut thresholds = vec![Vec::new(); max_bits as usize + 1];
        let mut buckets: Vec<Option<BucketTable>> = (0..=max_bits).map(|_| None).collect();
        for b in 1..=max_bits as usize {
            if by_width[b].is_empty() { continue; }
            let lv = codebooks::lloyd_max_normal(1usize << b);
            let th: Vec<f32> = lv.windows(2)
                .map(|w| ((f64::from(w[0]) + f64::from(w[1])) * 0.5) as f32)
                .collect();
            if b >= 5 {
                buckets[b] = Some(BucketTable::new(&lv, th.clone()));
            }
            levels[b] = lv;
            thresholds[b] = th;
        }
        let tier1 = std::mem::take(&mut by_width[1]);
        let tier2 = if max_bits >= 2 { std::mem::take(&mut by_width[2]) } else { Vec::new() };
        let tier3 = if max_bits >= 3 { std::mem::take(&mut by_width[3]) } else { Vec::new() };
        let tier4 = if max_bits >= 4 { std::mem::take(&mut by_width[4]) } else { Vec::new() };
        let wide = (5..=max_bits as usize)
            .filter_map(|b| {
                let cols = std::mem::take(&mut by_width[b]);
                (!cols.is_empty()).then_some((b as u8, cols))
            })
            .collect();
        Self {
            coded, sigma, inv_sigma, sigma_sq, widths, tier1, tier2, tier3, tier4, wide,
            levels, thresholds, buckets, gains: std::array::from_fn(gain),
        }
    }

    /// Score 8 candidate scales simultaneously; fixed 8-lane inner loops auto-vectorize.
    fn score_8(
        &self, scales: [f32; 8], const_dot: f32, const_norm: f32,
        z: &[f32], v_sigma: &[f32],
    ) -> ([f32; 8], [f32; 8]) {
        let mut dots = [const_dot; 8];
        let mut norms = [const_norm; 8];
        if !self.tier2.is_empty() {
            let th = &self.thresholds[2];
            let lv = &self.levels[2];
            let (t0, t1, t2) = (th[0], th[1], th[2]);
            let (l0, l1, l2, l3) = (lv[0], lv[1], lv[2], lv[3]);
            for &c in &self.tier2 {
                let (zj, vs, ss) = (z[c], v_sigma[c], self.sigma_sq[c]);
                for k in 0..8 {
                    let v = zj * scales[k];
                    let mut level = if v > t0 { l1 } else { l0 };
                    if v > t1 { level = l2; }
                    if v > t2 { level = l3; }
                    dots[k] += level * vs;
                    norms[k] += level * level * ss;
                }
            }
        }
        if !self.tier3.is_empty() {
            let th = &self.thresholds[3];
            let lv = &self.levels[3];
            let (t0, t1, t2, t3, t4, t5, t6) = (th[0], th[1], th[2], th[3], th[4], th[5], th[6]);
            let (l0, l1, l2, l3, l4, l5, l6, l7) =
                (lv[0], lv[1], lv[2], lv[3], lv[4], lv[5], lv[6], lv[7]);
            for &c in &self.tier3 {
                let (zj, vs, ss) = (z[c], v_sigma[c], self.sigma_sq[c]);
                for k in 0..8 {
                    let v = zj * scales[k];
                    let l01 = if v > t0 { l1 } else { l0 };
                    let l23 = if v > t2 { l3 } else { l2 };
                    let l45 = if v > t4 { l5 } else { l4 };
                    let l67 = if v > t6 { l7 } else { l6 };
                    let lo = if v > t1 { l23 } else { l01 };
                    let hi = if v > t5 { l67 } else { l45 };
                    let level = if v > t3 { hi } else { lo };
                    dots[k] += level * vs;
                    norms[k] += level * level * ss;
                }
            }
        }
        if !self.tier4.is_empty() {
            let th = &self.thresholds[4];
            let lv = &self.levels[4];
            for &c in &self.tier4 {
                let (zj, vs, ss) = (z[c], v_sigma[c], self.sigma_sq[c]);
                for k in 0..8 {
                    let v = zj * scales[k];
                    let mut idx = usize::from(v > th[7]) << 3;
                    idx |= usize::from(v > th[idx + 3]) << 2;
                    idx |= usize::from(v > th[idx + 1]) << 1;
                    idx |= usize::from(v > th[idx]);
                    let level = lv[idx];
                    dots[k] += level * vs;
                    norms[k] += level * level * ss;
                }
            }
        }
        for (b, cols) in &self.wide {
            let bucket = self.buckets[*b as usize].as_ref().unwrap();
            let (x_min, inv) = (bucket.x_min, bucket.approx_inv_step);
            let approx = bucket.approx_levels.as_slice();
            let hi_idx = (BucketTable::APPROX_SIZE - 1) as f32;
            for &c in cols {
                let (zj, vs, ss) = (z[c], v_sigma[c], self.sigma_sq[c]);
                for k in 0..8 {
                    let t = (zj * scales[k] - x_min) * inv + 1.0;
                    let idx = if t >= hi_idx {
                        BucketTable::APPROX_SIZE - 1
                    } else if t > 0.0 {
                        t as usize
                    } else {
                        0
                    };
                    let level = approx[idx];
                    dots[k] += level * vs;
                    norms[k] += level * level * ss;
                }
            }
        }
        (dots, norms)
    }

    /// Coarse-to-fine gain search for one row using reused scratch buffers.
    fn encode_row(
        &self, x: &[f32], z: &mut [f32], v_sigma: &mut [f32], out_levels: &mut [u32],
    ) -> f32 {
        let mut z_sq = 0.0f64;
        let mut square = 0.0f64;
        for j in 0..x.len() {
            let xj = x[j];
            let zj = xj * self.inv_sigma[j];
            z[j] = zj;
            v_sigma[j] = xj * self.sigma[j];
            z_sq += f64::from(zj) * f64::from(zj);
            square += f64::from(xj) * f64::from(xj);
        }
        let rms = (z_sq / x.len().max(1) as f64).sqrt() + f64::MIN_POSITIVE;
        // Symmetric 1-bit normal levels are invariant to every positive scale.
        let (mut const_dot, mut const_norm) = (0.0f32, 0.0f32);
        if !self.tier1.is_empty() {
            let l1 = self.levels[1][1];
            let l1_sq = l1 * l1;
            for &c in &self.tier1 {
                let lv = if z[c] > 0.0 { l1 } else { -l1 };
                const_dot += v_sigma[c] * lv;
                const_norm += self.sigma_sq[c] * l1_sq;
            }
        }
        let mut best = (f64::NEG_INFINITY, 0usize);
        let update = |best: &mut (f64, usize), points: &[usize], (dots, norms): ([f32; 8], [f32; 8])| {
            for (k, &p) in points.iter().enumerate() {
                let d = f64::from(dots[k]);
                let n = f64::from(norms[k]).max(f64::MIN_POSITIVE);
                let energy = d * d / n;
                if energy > best.0 || (energy == best.0 && p < best.1) {
                    *best = (energy, p);
                }
            }
        };
        let coarse_scales = COARSE_POINTS.map(|p| (self.gains[p] / rms) as f32);
        let scored = self.score_8(coarse_scales, const_dot, const_norm, z, v_sigma);
        update(&mut best, &COARSE_POINTS, scored);

        let center = best.1;
        let mut fine = [center; 8];
        let mut nf = 0usize;
        for offset in 1..=FINE_RADIUS {
            if center >= offset { fine[nf] = center - offset; nf += 1; }
            if center + offset < GAIN_POINTS { fine[nf] = center + offset; nf += 1; }
        }
        if nf > 0 {
            let fine_scales = fine.map(|p| (self.gains[p] / rms) as f32);
            let scored = self.score_8(fine_scales, const_dot, const_norm, z, v_sigma);
            update(&mut best, &fine[..nf], scored);
        }

        let scale = (self.gains[best.1] / rms) as f32;
        let mut dot = 0.0f64;
        for j in 0..x.len() {
            let b = self.widths[j] as usize;
            let code = match b {
                1 => usize::from(z[j] > 0.0),
                2..=4 => {
                    let v = z[j] * scale;
                    self.thresholds[b].partition_point(|&t| t < v)
                }
                _ => self.buckets[b].as_ref().unwrap().quantize_exact(z[j] * scale),
            };
            out_levels[j] = code as u32;
            dot += f64::from(x[j]) * f64::from(self.levels[b][code]) * f64::from(self.sigma[j]);
        }
        if dot.abs() > MIN_DOT { (square / dot) as f32 } else { 0.0 }
    }
}

/// A fitted model, unpacked.
struct Fitted {
    dim: usize,
    widths: Vec<u8>,
    table: Array1<f32>,
    /// One rotation per width group, ascending width; empty unless `rotate` is on.
    rotations: Vec<Array2<f32>>,
}

impl Fitted {
    /// The coded coordinates, in order.
    fn coded(&self) -> Vec<usize> {
        (0..self.dim).filter(|&j| self.widths[j] > 0).collect()
    }

    /// `x` turned into the coordinates the levels live in.
    fn rotated(&self, x: ArrayView2<f32>) -> Array2<f32> {
        let mut out = x.to_owned();
        rotate_groups(&self.rotations, &self.widths, &mut out, false);
        out
    }
}

impl CastAlloc {
    /// `bits` average bits per dim, spent as integer widths in `0..=max_bits`
    /// (`max_bits` in `1..=CodeLayout::MAX_BITS`, enforced by the quantizer builder).
    pub fn new(bits: f32, codebook: AllocCodebook, max_bits: u8) -> Self {
        Self {
            bits,
            max_bits,
            codebook,
            rule: AllocRule::Brandt,
            power: 1.0,
            rotation_seed: None,
            rescale: false,
        }
    }

    /// The same rounder with allocation rule `rule` (default `Brandt`).
    pub fn with_rule(self, rule: AllocRule) -> Self {
        Self { rule, ..self }
    }

    /// The same rounder allocating on `variance^power` (default 1, the MSE weighting).
    pub fn with_power(self, power: f32) -> Self {
        Self { power, ..self }
    }

    /// The same rounder with a random rotation, from `seed`, inside each width group.
    pub fn with_rotation(self, seed: u64) -> Self {
        Self {
            rotation_seed: Some(seed),
            ..self
        }
    }

    /// The same rounder with the per-vector gain search and stored factor.
    pub fn with_rescale(self) -> Self {
        assert!(
            matches!(self.codebook, AllocCodebook::Normal),
            "rescale searches gains on the normal codebook"
        );
        Self {
            rescale: true,
            ..self
        }
    }

    fn allocate_moments(&self, moments: &[f32]) -> Vec<u8> {
        let weights: Vec<f32> = moments.iter().map(|&s2| s2.max(0.0).powf(self.power)).collect();
        allocate(&weights, (self.bits * moments.len() as f32).round() as usize,
            self.max_bits, self.rule)
    }

    fn rotations(&self, widths: &[u8]) -> Vec<Array2<f32>> {
        match self.rotation_seed {
            None => Vec::new(),
            Some(seed) => groups(widths).par_iter().map(|(w, cols)| {
                math::random_orthogonal(&mut math::seed(seed.wrapping_add(*w as u64)), cols.len())
            }).collect(),
        }
    }

    fn fit_table(&self, vectors: ArrayView2<f32>, widths: &[u8]) -> Array1<f32> {
        let variances = second_moments(vectors);
        let mut table = Vec::new();
        for (j, &b) in widths.iter().enumerate().filter(|(_, &b)| b > 0) {
            match self.codebook {
                AllocCodebook::Kmeans => {
                    let col: Vec<f32> = vectors.column(j).iter().copied().collect();
                    table.extend(math::lloyd_1d(&col, 1usize << b, ITERS));
                }
                AllocCodebook::Normal => table.push(variances[j].sqrt()),
            }
        }
        Array1::from(table)
    }

    /// The fitted model: rotations follow the level table only when `rotate` is on.
    fn fitted(&self, model: &[u8]) -> Fitted {
        let (dim, widths, table, rotations) = match self.rotation_seed {
            Some(_) => coding::unpack_model(model),
            None => {
                let (dim, widths, table) = coding::unpack_model(model);
                (dim, widths, table, Vec::new())
            }
        };
        Fitted {
            dim,
            widths,
            table,
            rotations,
        }
    }

    /// The per-coordinate bit widths of a fitted model (0 = dropped).
    pub fn widths(model: &[u8]) -> Vec<u8> {
        coding::unpack_model_head::<(usize, Vec<u8>)>(model).1
    }

    /// The code layout: one level per coded coordinate at its width, then the factor.
    fn layout(&self, widths: &[u8]) -> MixedLayout {
        MixedLayout::new(widths.iter().copied().filter(|&b| b > 0).collect())
            .scalars(usize::from(self.rescale))
    }

    /// The codes' levels `(n x coded)` and, under `rescale`, their factors.
    fn unpack(&self, widths: &[u8], codes: &[&[u8]]) -> (Array2<u32>, Option<Array1<f32>>) {
        let layout = self.layout(widths);
        if self.rescale {
            let (levels, [factors]) = layout.unpack::<1>(codes);
            (levels, Some(factors))
        } else {
            (layout.unpack::<0>(codes).0, None)
        }
    }

    /// Each coordinate's sorted codebook (empty for a dropped coordinate).
    fn codebooks(&self, widths: &[u8], table: &Array1<f32>) -> Vec<Vec<f32>> {
        let mut at = 0; // cursor into the table
        widths
            .iter()
            .map(|&b| {
                if b == 0 {
                    return Vec::new();
                }
                let levels = 1usize << b;
                match self.codebook {
                    AllocCodebook::Kmeans => {
                        at += levels;
                        table.slice(ndarray::s![at - levels..at]).to_vec()
                    }
                    AllocCodebook::Normal => {
                        at += 1;
                        let sigma = table[at - 1];
                        codebooks::lloyd_max_normal(levels)
                            .iter()
                            .map(|c| c * sigma)
                            .collect()
                    }
                }
            })
            .collect()
    }

    /// Levels and factors of `x` (already rotated) under `rescale`: the gain search per vector.
    fn encode_rescaled(&self, fitted: &Fitted, x: ArrayView2<f32>) -> (Array2<u32>, Array1<f32>) {
        let plan = RescalePlan::new(fitted, self.max_bits);
        let m = plan.coded.len();
        let all_coded = m == fitted.dim;
        let mut levels = Array2::<u32>::zeros((x.nrows(), m));
        let mut factors = Array1::zeros(x.nrows());
        let mut values = vec![0.0f32; m];
        let mut z = vec![0.0f32; m];
        let mut v_sigma = vec![0.0f32; m];
        for (i, row) in x.rows().into_iter().enumerate() {
            let out = levels.row_mut(i).into_slice().expect("row-major levels");
            let slice = if all_coded {
                if let Some(s) = row.as_slice() { s } else {
                    for (dst, &v) in values.iter_mut().zip(row) { *dst = v; }
                    &values
                }
            } else {
                for (dst, &j) in values.iter_mut().zip(&plan.coded) { *dst = row[j]; }
                &values
            };
            factors[i] = plan.encode_row(slice, &mut z, &mut v_sigma, out);
        }
        (levels, factors)
    }

    /// `q_j * level` for every coded coordinate's levels, compiled for one rotated query.
    fn packed_lut(&self, widths: &[u8], codebooks: &[Vec<f32>], query: ArrayView1<f32>) -> PackedLut {
        let mut raw = Vec::with_capacity(codebooks.iter().map(Vec::len).sum());
        for (levels, &q) in codebooks.iter().zip(query) {
            raw.extend(levels.iter().map(|&c| q * c));
        }
        PackedLut::new(widths, &raw)
    }

    /// Look each code up to its codeword (the reconstruction this stage owns).
    fn dequant(&self, model: &[u8], codes: &[&[u8]]) -> Array2<f32> {
        let fitted = self.fitted(model);
        let cbs = self.codebooks(&fitted.widths, &fitted.table);
        let (levels, factors) = self.unpack(&fitted.widths, codes);
        let coded = fitted.coded();
        let mut out = Array2::zeros((codes.len(), fitted.dim));
        for (i, row) in levels.rows().into_iter().enumerate() {
            for (&j, &l) in coded.iter().zip(row) {
                out[[i, j]] = cbs[j][l as usize];
            }
        }
        if let Some(f) = factors {
            math::scale_rows(&mut out, f.view());
        }
        rotate_groups(&fitted.rotations, &fitted.widths, &mut out, true);
        out
    }
}

impl Primitive for CastAlloc {
    fn describe() -> &'static str {
        "round each coordinate with its own 1-D codebook, integer bits allocated by variance"
    }

    fn fit(&self, vectors: ArrayView2<f32>, _queries: Option<ArrayView2<f32>>) -> Vec<u8> {
        let d = vectors.ncols();
        let widths = self.allocate_moments(&second_moments(vectors));
        let rotations = self.rotations(&widths);
        // Rotation spreads each group's variance, so the codebooks fit the turned coordinates.
        let mut x = vectors.to_owned();
        rotate_groups(&rotations, &widths, &mut x, false);
        let table = self.fit_table(x.view(), &widths);
        match self.rotation_seed {
            Some(_) => coding::pack_model((d, widths, table, rotations)),
            None => coding::pack_model((d, widths, table)),
        }
    }

    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        let fitted = self.fitted(model);
        let rotated = (!fitted.rotations.is_empty()).then(|| fitted.rotated(vectors));
        let x: ArrayView2<'_, f32> = match &rotated {
            Some(r) => r.view(),
            None => vectors.view(),
        };
        let layout = self.layout(&fitted.widths);
        if self.rescale {
            let (levels, factors) = self.encode_rescaled(&fitted, x);
            return layout.pack(levels.view(), &[factors.view()]);
        }
        let cbs = self.codebooks(&fitted.widths, &fitted.table);
        let coded = fitted.coded();
        let mut levels = Array2::<u32>::zeros((x.nrows(), coded.len()));
        for (i, row) in x.rows().into_iter().enumerate() {
            for (c, &j) in coded.iter().enumerate() {
                levels[[i, c]] = codebooks::nearest(&cbs[j], row[j]) as u32;
            }
        }
        layout.pack(levels.view(), &[])
    }

    fn apply(&self, model: &[u8], vectors: &mut Array2<f32>, codes: &[&[u8]]) {
        *vectors -= &self.dequant(model, codes); // residual
    }

    fn reconstruct(
        &self,
        model: &[u8],
        codes: &[&[u8]],
        child_recons: Option<ArrayView2<f32>>,
    ) -> Array2<f32> {
        let mut out = self.dequant(model, codes); // (n x d), d read off the model
        if let Some(child) = child_recons {
            out += &child;
        }
        out
    }

    fn score(
        &self,
        model: &[u8],
        queries: ArrayView2<f32>,
        codes: &[&[u8]],
        child_scores: Option<ArrayView2<f32>>,
    ) -> Array2<f32> {
        // ADC over coordinates: per query, compile q_j * level into byte/nibble tables, then
        // scan each packed code directly instead of unpacking an (n_c x d) level matrix.
        let fitted = self.fitted(model);
        let codebooks = self.codebooks(&fitted.widths, &fitted.table);
        let coded = fitted.coded();
        let widths: Vec<u8> = coded.iter().map(|&j| fitted.widths[j]).collect();
        let queries = fitted.rotated(queries); // <q, y R^T> = <q R, y>
        let mut out = Array2::zeros((queries.nrows(), codes.len()));
        for (query, mut row) in queries.rows().into_iter().zip(out.rows_mut()) {
            let lut = self.packed_lut(&widths, &codebooks, query);
            for (score, &code) in row.iter_mut().zip(codes) {
                *score = if self.rescale {
                    let (levels, factor) = coding::split_scalar(code);
                    lut.score_payload(levels) * factor
                } else {
                    lut.score_payload(code)
                };
            }
        }
        if let Some(child) = child_scores {
            out += &child;
        }
        out
    }

    fn code_bytes(&self, model: &[u8], _in_dim: usize) -> Option<usize> {
        if model.is_empty() {
            return None; // widths are learned at fit
        }
        Some(self.layout(&Self::widths(model)).byte_len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::testing::{assert_pipeline_scores, refs, with_variances};
    use crate::{Center, PcaRotate};

    #[test]
    fn allocation_follows_the_spectrum() {
        let v = [100.0, 9.0, 1.0, 0.01];
        // Brandt picks in gain order: j0 (100), j0 (25), j1 (9), j0 (6.25), j1 (2.25).
        let bits = allocate(&v, 5, 8, AllocRule::Brandt);
        assert_eq!(bits, vec![3, 2, 0, 0]);
        assert_eq!(bits.iter().map(|&b| b as usize).sum::<usize>(), 5);
        // Normal: j0 (63.7), j0 (24.6), j0 (8.29), j1 (5.73), j0 (2.50).
        assert_eq!(allocate(&v, 5, 8, AllocRule::Normal), vec![4, 1, 0, 0]);
    }

    /// `Brandt` is Algorithm 1 of Brandt (CVPR 2010) run literally on `log2 sigma`.
    #[test]
    fn brandt_rule_is_algorithm_1() {
        let algorithm_1 = |v: &[f32], b: usize| {
            let mut h: Vec<f64> = v.iter().map(|&s2| 0.5 * (s2 as f64).log2()).collect();
            let mut bits = vec![0u8; v.len()];
            for _ in 0..b {
                let i = (0..h.len()).fold(0, |m, i| if h[i] > h[m] { i } else { m });
                bits[i] += 1;
                h[i] -= 1.0;
            }
            bits
        };
        let v = [7.3f32, 3.1, 2.2, 0.9, 0.41, 0.17, 0.05];
        for budget in 0..=24 {
            assert_eq!(allocate(&v, budget, 8, AllocRule::Brandt), algorithm_1(&v, budget), "budget {budget}");
        }
    }

    /// The greedy matches a brute-force minimum of the Lloyd-Max distortion over every
    /// allocation of the budget.
    #[test]
    fn allocation_is_the_exact_lloyd_max_optimum() {
        let d_lm = |b: u8| 1.0 - LM_GAIN[..b as usize].iter().sum::<f32>();
        let cost = |v: &[f32], bits: &[u8]| v.iter().zip(bits).map(|(&s2, &b)| s2 * d_lm(b)).sum::<f32>();
        let v = [5.0f32, 2.0, 0.9, 0.3];
        for budget in 0..=16usize {
            let mut best = f32::INFINITY;
            for code in 0..9usize.pow(4) {
                let bits: Vec<u8> = (0..4).map(|j| (code / 9usize.pow(j) % 9) as u8).collect();
                if bits.iter().map(|&b| b as usize).sum::<usize>() == budget {
                    best = best.min(cost(&v, &bits));
                }
            }
            let got = cost(&v, &allocate(&v, budget, 8, AllocRule::Normal));
            assert!(got <= best * (1.0 + 1e-6), "budget {budget}: greedy {got} vs optimum {best}");
        }
    }

    #[test]
    fn allocation_respects_the_cap() {
        for rule in [AllocRule::Brandt, AllocRule::Normal] {
            assert_eq!(allocate(&[100.0, 1.0], 4, 2, rule), vec![2, 2]); // both capped
            assert_eq!(allocate(&[100.0, 1.0], 3, 2, rule), vec![2, 1]);
            assert_eq!(allocate(&[100.0, 1.0], 8, 2, rule), vec![2, 2]); // budget beyond the cap is unspendable
            assert_eq!(allocate(&[100.0, 0.0], 4, 8, rule), vec![4, 0]); // zero variance never gains
        }
    }

    #[test]
    fn code_bytes_matches_emitted_for_both_codebooks() {
        let v = with_variances(300, &[16.0, 4.0, 1.0, 0.25, 0.1, 0.05], 1);
        let mut lens = Vec::new();
        for cb in [AllocCodebook::Kmeans, AllocCodebook::Normal] {
            let cast = CastAlloc::new(2.0, cb, 8); // budget 12 bits over 6 dims
            let model = cast.fit(v.view(), None);
            let codes = cast.encode(&model, v.view());
            assert_eq!(cast.code_bytes(&model, 6), Some(codes[0].len()));
            assert_eq!(codes[0].len(), 2); // 12 bits -> 2 bytes
            assert!(cast.code_bytes(&[], 6).is_none());
            lens.push(codes[0].len());
        }
        assert_eq!(lens[0], lens[1]);
    }

    #[test]
    fn dropped_coordinates_reconstruct_as_zero() {
        let v = with_variances(300, &[100.0, 1.0, 0.001], 2);
        let cast = CastAlloc::new(1.0, AllocCodebook::Kmeans, 8); // 3 bits: all to j0 (gains 100, 25, 6.25 > 1)
        let model = cast.fit(v.view(), None);
        let widths = CastAlloc::widths(&model);
        assert_eq!(widths, vec![3, 0, 0]);
        let codes = cast.encode(&model, v.view());
        let recon = cast.reconstruct(&model, &refs(&codes), None);
        assert!(recon
            .column(1)
            .iter()
            .chain(recon.column(2))
            .all(|&x| x == 0.0));
    }

    #[test]
    fn score_matches_reconstruction_standalone_and_in_pipeline() {
        let v = with_variances(120, &[8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05], 4);
        let q = math::gaussian(&mut math::seed(5), (5, 8));
        for cb in [AllocCodebook::Kmeans, AllocCodebook::Normal] {
            assert_pipeline_scores(
                vec![Box::new(CastAlloc::new(2.0, cb, 8)) as Box<dyn Primitive>],
                v.view(),
                q.view(),
                None,
                1e-3,
            );
            assert_pipeline_scores(
                vec![
                    Box::new(Center) as Box<dyn Primitive>,
                    Box::new(PcaRotate::default()),
                    Box::new(CastAlloc::new(2.0, cb, 8)),
                ],
                v.view(),
                q.view(),
                None,
                1e-3,
            );
        }
    }

    /// A power above 1 moves bits from the tail of the spectrum to its head.
    #[test]
    fn power_tilts_the_allocation_toward_the_head() {
        // Gains, power 1: 0.64 (j0), then j1's 0.32 beats j0's 0.25. Power 1.5 weighs j1
        // at 0.35, so j0's 0.25 beats j1's 0.22.
        let v = with_variances(4000, &[1.0, 0.5], 6);
        let fit = |power| {
            let cast = CastAlloc::new(1.0, AllocCodebook::Normal, 8)
                .with_rule(AllocRule::Normal)
                .with_power(power);
            CastAlloc::widths(&cast.fit(v.view(), None))
        };
        assert_eq!(fit(1.0), vec![1, 1]);
        assert_eq!(fit(1.5), vec![2, 0]);
    }

    /// Every switch combination scores exactly against its own reconstruction, alone and
    /// behind Center -> PcaRotate.
    #[test]
    fn switches_score_against_their_reconstruction() {
        let v = with_variances(150, &[8.0, 4.0, 4.0, 2.0, 1.0, 1.0, 0.5, 0.1], 7);
        let q = math::gaussian(&mut math::seed(8), (5, 8));
        let variants = || {
            let base = || CastAlloc::new(2.0, AllocCodebook::Normal, 8).with_rule(AllocRule::Normal);
            vec![
                base().with_rotation(3),
                base().with_rescale(),
                base().with_power(1.5).with_rotation(3).with_rescale(),
            ]
        };
        for cast in variants() {
            assert_pipeline_scores(vec![Box::new(cast) as Box<dyn Primitive>], v.view(), q.view(), None, 1e-3);
        }
        for cast in variants() {
            assert_pipeline_scores(
                vec![Box::new(Center) as Box<dyn Primitive>, Box::new(PcaRotate::default()), Box::new(cast)],
                v.view(),
                q.view(),
                None,
                1e-3,
            );
        }
    }

    /// Rotation keeps the bit layout and is undone exactly: at 8 bits a coordinate the
    /// round trip is near-lossless with or without it.
    #[test]
    fn rotation_is_undone_on_reconstruction() {
        let v = with_variances(200, &[4.0, 4.0, 4.0, 1.0, 1.0, 1.0], 9);
        let plain = CastAlloc::new(8.0, AllocCodebook::Kmeans, 8);
        let turned = CastAlloc::new(8.0, AllocCodebook::Kmeans, 8).with_rotation(5);
        for cast in [plain, turned] {
            let model = cast.fit(v.view(), None);
            let codes = cast.encode(&model, v.view());
            assert_eq!(codes[0].len(), 6);
            let recon = cast.reconstruct(&model, &refs(&codes), None);
            let err = (&recon - &v).mapv(|x| x * x).mean().unwrap();
            assert!(err < 1e-3, "mse {err}");
        }
    }

    /// The stored factor makes the codeword's projection onto x exact: <x, codeword> = |x|^2.
    #[test]
    fn rescale_factor_preserves_the_self_dot() {
        let v = with_variances(100, &[4.0, 2.0, 1.0, 0.5], 10);
        let cast = CastAlloc::new(2.0, AllocCodebook::Normal, 8).with_rescale(); // every coordinate coded
        let model = cast.fit(v.view(), None);
        assert!(CastAlloc::widths(&model).iter().all(|&b| b > 0));
        let codes = cast.encode(&model, v.view());
        assert_eq!(cast.code_bytes(&model, 4), Some(codes[0].len())); // 8 bits + the factor
        assert_eq!(codes[0].len(), 1 + 4);
        let recon = cast.reconstruct(&model, &refs(&codes), None);
        for (x, c) in v.rows().into_iter().zip(recon.rows()) {
            let (self_dot, cross) = (x.dot(&x), x.dot(&c));
            assert!((self_dot - cross).abs() < 1e-3 * self_dot.max(1.0), "{self_dot} vs {cross}");
        }
    }

    #[test]
    fn gain_lookup_matches_exact_rounding() {
        for bits in 5..=8 {
            let levels = codebooks::lloyd_max_normal(1 << bits);
            let thresholds: Vec<f32> = levels.windows(2)
                .map(|w| ((f64::from(w[0]) + f64::from(w[1])) * 0.5) as f32)
                .collect();
            let bucket = BucketTable::new(&levels, thresholds);
            for i in -10000..=10000 {
                let z = i as f32 * 0.0007;
                let got = bucket.quantize_exact(z);
                let want = codebooks::nearest(&levels, z);
                assert!((levels[got] - z).abs() <= (levels[want] - z).abs() + 1e-6);
            }
        }
    }

    /// High-width gain selection must round at every grid point (TieredQ #80).
    #[test]
    fn high_width_gain_search_keeps_reconstruction_accuracy() {
        let v = with_variances(500, &[1.0; 16], 12);
        let mse = |bits| {
            let cast = CastAlloc::new(bits, AllocCodebook::Normal, 8).with_rescale();
            let model = cast.fit(v.view(), None);
            let codes = cast.encode(&model, v.view());
            let recon = cast.reconstruct(&model, &refs(&codes), None);
            (&recon - &v).mapv(|x| x * x).mean().unwrap()
        };
        assert!(mse(8.0) < mse(6.0));
    }

    /// The gain search never does worse than the unscaled rounding in angle.
    #[test]
    fn rescale_beats_plain_rounding_in_angle() {
        let v = with_variances(300, &[8.0, 4.0, 2.0, 1.0, 0.5, 0.25], 11);
        let cos = |cast: CastAlloc| {
            let model = cast.fit(v.view(), None);
            let recon = cast.reconstruct(&model, &refs(&cast.encode(&model, v.view())), None);
            v.rows()
                .into_iter()
                .zip(recon.rows())
                .map(|(x, c)| x.dot(&c) / (x.dot(&x) * c.dot(&c)).sqrt().max(f32::MIN_POSITIVE))
                .sum::<f32>()
        };
        let plain = cos(CastAlloc::new(1.0, AllocCodebook::Normal, 8));
        let searched = cos(CastAlloc::new(1.0, AllocCodebook::Normal, 8).with_rescale());
        assert!(searched >= plain - 1e-3, "{searched} vs {plain}");
    }
}
