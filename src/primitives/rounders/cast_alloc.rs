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

use ndarray::{Array1, Array2, ArrayView2, Axis};

use crate::coding::MixedLayout;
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
pub(crate) const LM_GAIN: [f32; 8] = [
    6.3662e-1, 2.4590e-1, 8.2934e-2, 2.5047e-2, 6.9963e-3, 1.8604e-3, 4.8076e-4, 1.2229e-4,
];

/// `rescale` gains: `GAIN_POINTS` log-spaced points over `2^-GAIN_OCTAVES..=2^GAIN_OCTAVES`.
const GAIN_POINTS: usize = 49;
const GAIN_OCTAVES: f64 = 1.0;
/// The search tries every `COARSE_STRIDE`-th gain plus the last, then the `FINE_RADIUS`
/// gains on either side of the coarse winner (TieredQ's coarse-to-fine pass).
const COARSE_STRIDE: usize = 7;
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

/// Round `z * scale` with each coordinate's N(0,1) book into `levels`; return
/// `(<x, codeword>, |codeword|^2)` for the codeword `sigma * book[level]`.
fn round_scaled(
    x: &[f32],
    z: &[f64],
    sigma: &[f32],
    books: &[&[f32]],
    scale: f64,
    levels: &mut [u32],
) -> (f64, f64) {
    let (mut dot, mut norm) = (0.0, 0.0);
    for j in 0..x.len() {
        let l = codebooks::nearest(books[j], (z[j] * scale) as f32);
        levels[j] = l as u32;
        let c = books[j][l] as f64 * sigma[j] as f64;
        dot += x[j] as f64 * c;
        norm += c * c;
    }
    (dot, norm)
}

/// TieredQ's per-vector gain search over one vector's coded coordinates `x`: write the
/// levels whose codeword has the smallest angle to `x` and return its factor
/// `|x|^2 / <x, codeword>`.
fn gain_search(x: &[f32], sigma: &[f32], books: &[&[f32]], levels: &mut [u32]) -> f32 {
    let z: Vec<f64> = x.iter().zip(sigma).map(|(&v, &s)| v as f64 / s as f64).collect();
    let rms = (z.iter().map(|v| v * v).sum::<f64>() / z.len() as f64).sqrt() + f64::MIN_POSITIVE;
    let mut best = (f64::NEG_INFINITY, 0usize); // (cos^2 * |x|^2, grid point)
    let mut consider = |p: usize, best: &mut (f64, usize)| {
        let (dot, norm) = round_scaled(x, &z, sigma, books, gain(p) / rms, levels);
        let energy = dot * dot / norm.max(f64::MIN_POSITIVE);
        if energy > best.0 || (energy == best.0 && p < best.1) {
            *best = (energy, p);
        }
    };
    let mut coarse: Vec<usize> = (0..GAIN_POINTS).step_by(COARSE_STRIDE).collect();
    if coarse.last() != Some(&(GAIN_POINTS - 1)) {
        coarse.push(GAIN_POINTS - 1);
    }
    for p in coarse {
        consider(p, &mut best);
    }
    let center = best.1;
    for offset in 1..=FINE_RADIUS {
        if center >= offset {
            consider(center - offset, &mut best);
        }
        if center + offset < GAIN_POINTS {
            consider(center + offset, &mut best);
        }
    }
    let (dot, _) = round_scaled(x, &z, sigma, books, gain(best.1) / rms, levels);
    let square: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    if dot.abs() > MIN_DOT {
        (square / dot) as f32
    } else {
        0.0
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
    fn encode_rescaled(&self, fitted: &Fitted, x: &Array2<f32>) -> (Array2<u32>, Array1<f32>) {
        let coded = fitted.coded();
        let sigma = fitted.table.to_vec(); // one sigma per coded coordinate
        let tables: Vec<Vec<f32>> = (0..=self.max_bits)
            .map(|b| codebooks::lloyd_max_normal(1usize << b))
            .collect();
        let books: Vec<&[f32]> = coded
            .iter()
            .map(|&j| tables[fitted.widths[j] as usize].as_slice())
            .collect();
        let mut levels = Array2::<u32>::zeros((x.nrows(), coded.len()));
        let mut factors = Array1::zeros(x.nrows());
        for (i, row) in x.rows().into_iter().enumerate() {
            let values: Vec<f32> = coded.iter().map(|&j| row[j]).collect();
            let out = levels.row_mut(i).into_slice().expect("row-major levels");
            factors[i] = gain_search(&values, &sigma, &books, out);
        }
        (levels, factors)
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
        let weights: Vec<f32> = second_moments(vectors)
            .iter()
            .map(|&s2| s2.powf(self.power))
            .collect();
        let widths = allocate(
            &weights,
            (self.bits * d as f32).round() as usize,
            self.max_bits,
            self.rule,
        );
        let rotations: Vec<Array2<f32>> = match self.rotation_seed {
            None => Vec::new(),
            Some(seed) => groups(&widths)
                .iter()
                .map(|(w, cols)| {
                    math::random_orthogonal(&mut math::seed(seed.wrapping_add(*w as u64)), cols.len())
                })
                .collect(),
        };
        // Rotation spreads each group's variance, so the codebooks fit the turned coordinates.
        let mut x = vectors.to_owned();
        rotate_groups(&rotations, &widths, &mut x, false);
        let variances = second_moments(x.view());
        let mut table = Vec::new();
        for (j, &b) in widths.iter().enumerate().filter(|(_, &b)| b > 0) {
            match self.codebook {
                AllocCodebook::Kmeans => {
                    let col: Vec<f32> = x.column(j).iter().copied().collect();
                    table.extend(math::lloyd_1d(&col, 1usize << b, ITERS));
                }
                AllocCodebook::Normal => table.push(variances[j].sqrt()),
            }
        }
        let table = Array1::from(table);
        match self.rotation_seed {
            Some(_) => coding::pack_model((d, widths, table, rotations)),
            None => coding::pack_model((d, widths, table)),
        }
    }

    fn encode(&self, model: &[u8], vectors: ArrayView2<f32>) -> Vec<Vec<u8>> {
        let fitted = self.fitted(model);
        let x = fitted.rotated(vectors);
        let layout = self.layout(&fitted.widths);
        if self.rescale {
            let (levels, factors) = self.encode_rescaled(&fitted, &x);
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
        // ADC over coordinates: per query, tabulate q_j * level for every coded
        // coordinate's levels, then each candidate is a sum of table lookups.
        let fitted = self.fitted(model);
        let cbs = self.codebooks(&fitted.widths, &fitted.table);
        let coded = fitted.coded();
        let offsets: Vec<usize> = coded
            .iter()
            .scan(0, |at, &j| {
                let here = *at;
                *at += cbs[j].len();
                Some(here)
            })
            .collect();
        let (levels, factors) = self.unpack(&fitted.widths, codes); // (n_c x coded)
        let queries = fitted.rotated(queries); // <q, y R^T> = <q R, y>
        let mut lut = Vec::with_capacity(coded.iter().map(|&j| cbs[j].len()).sum());
        let mut out = Array2::zeros((queries.nrows(), codes.len()));
        for (qi, q) in queries.rows().into_iter().enumerate() {
            lut.clear();
            for &j in &coded {
                lut.extend(cbs[j].iter().map(|&c| q[j] * c));
            }
            for (ci, row) in levels.rows().into_iter().enumerate() {
                out[[qi, ci]] = row
                    .iter()
                    .zip(&offsets)
                    .map(|(&l, &o)| lut[o + l as usize])
                    .sum();
            }
        }
        if let Some(f) = factors {
            math::scale_cols(&mut out, f.view());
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
