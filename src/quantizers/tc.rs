//! `tc`: Transform Coding (Brandt 2010) — center, rotate onto the principal axes, then
//! quantize each component with its own 1-D codebook, integer bits allocated by variance
//! under an average budget of `bits` per dim.

use std::collections::BTreeMap;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

use super::catalog::{get, get_or, FromParam};
use crate::coding::CodeLayout;
use crate::{AllocCodebook, AllocRule, CastAlloc, Center, Params, PcaRotate, Pipeline, Quantizer};

/// The `tc` family. `alloc` picks the allocation rule: `brandt` (Brandt's Algorithm 1, the
/// high-rate `sigma^2 4^-b` model; default) or `normal` (exact Gaussian Lloyd-Max distortion).
/// `codebook` picks the per-component 1-D codebook: `kmeans` (Brandt, default) or `normal`
/// (sigma-scaled Lloyd-Max grid); `max_bits` caps any one component; `power` allocates on
/// `variance^power` (default 1, the MSE weighting).
pub struct Tc(pub Pipeline);

/// Index of the `CastAlloc` stage in the pipeline.
const ALLOC_STAGE: usize = 2;

impl Tc {
    /// `CastAlloc` at `bits` average bits per dim with per-component widths in
    /// `0..=max_bits`, allocating on `variance^power`.
    pub fn cast(
        bits: f32,
        rule: AllocRule,
        codebook: AllocCodebook,
        max_bits: u8,
        power: f32,
    ) -> Result<CastAlloc> {
        ensure!(
            (1..=CodeLayout::MAX_BITS).contains(&max_bits),
            "max_bits must be in 1..={}, got {max_bits}",
            CodeLayout::MAX_BITS
        );
        ensure!(
            bits > 0.0 && bits <= max_bits as f32,
            "bits must be in (0, max_bits={max_bits}], got {bits}"
        );
        ensure!(power > 0.0, "power must be positive, got {power}");
        Ok(CastAlloc::new(bits, codebook, max_bits).with_rule(rule).with_power(power))
    }

    /// Center, rotate onto the principal axes, then `cast`.
    pub fn pipeline(cast: CastAlloc, dim: usize) -> Result<Pipeline> {
        Pipeline::new(
            dim,
            vec![Box::new(Center), Box::new(PcaRotate::default()), Box::new(cast)],
        )
    }
}

impl FromParam for AllocRule {
    fn from_value(v: &Value) -> Result<Self> {
        match v.as_str().context("must be a string")? {
            "brandt" => Ok(AllocRule::Brandt),
            "normal" => Ok(AllocRule::Normal),
            other => bail!("unknown alloc `{other}` (expected `brandt` or `normal`)"),
        }
    }
}

impl FromParam for AllocCodebook {
    fn from_value(v: &Value) -> Result<Self> {
        match v.as_str().context("must be a string")? {
            "kmeans" => Ok(AllocCodebook::Kmeans),
            "normal" => Ok(AllocCodebook::Normal),
            other => bail!("unknown codebook `{other}` (expected `kmeans` or `normal`)"),
        }
    }
}

impl Quantizer for Tc {
    fn name() -> &'static str {
        "tc"
    }

    fn display_name() -> &'static str {
        "TC"
    }

    fn params() -> &'static [&'static str] {
        &["bits", "alloc", "codebook", "max_bits", "power"]
    }

    fn describe() -> &'static str {
        "Center -> PcaRotate -> CastAlloc(bits; Brandt allocation unless `alloc` is normal)"
    }

    fn build(p: &Params, _seed: u64, dim: usize) -> Result<Self> {
        let cast = Self::cast(
            get(p, "bits")?,
            get_or(p, "alloc", AllocRule::Brandt)?,
            get_or(p, "codebook", AllocCodebook::Kmeans)?,
            get_or(p, "max_bits", CodeLayout::MAX_BITS)?,
            get_or(p, "power", 1.0)?,
        )?;
        Ok(Self(Self::pipeline(cast, dim)?))
    }

    crate::pipeline_quantizer!();

    /// `bits 0×402 1×190 2×120 3×40 4×16`: how many principal components got each width,
    /// read off the `CastAlloc` model.
    fn fit_note(&self, model: &[u8]) -> Option<String> {
        let mut counts = BTreeMap::new();
        for b in CastAlloc::widths(self.0.stage_model(model, ALLOC_STAGE)) {
            *counts.entry(b).or_insert(0usize) += 1;
        }
        let hist: Vec<String> = counts.iter().map(|(b, n)| format!("{b}×{n}")).collect();
        Some(format!("bits {}", hist.join(" ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math;
    use crate::util::testing::{assert_close, params, refs, with_variances};
    use ndarray::Array2;
    use serde_json::{json, Value};

    /// The `tc` quantizer over input dim `dim` from JSON params.
    fn tc(pairs: &[(&str, Value)], dim: usize) -> Result<Tc> {
        Tc::build(&params(pairs), 1, dim)
    }

    /// Mean squared reconstruction error of `codec` over `v`.
    fn mse(codec: &dyn Quantizer, v: &Array2<f32>) -> f32 {
        let model = codec.fit(v.view(), None);
        let codes = codec.encode(&model, v.view());
        let recon = codec.reconstruct(&model, &refs(&codes));
        (&recon - v).mapv(|x| x * x).mean().unwrap()
    }

    #[test]
    fn rejects_bad_params() {
        assert!(tc(&[("bits", json!(0))], 8).is_err()); // no bits
        assert!(tc(&[("bits", json!(9))], 8).is_err()); // above the default cap
        assert!(tc(&[("bits", json!(3)), ("max_bits", json!(2))], 8).is_err()); // above max_bits
        assert!(tc(&[("bits", json!(2)), ("max_bits", json!(9))], 8).is_err()); // cap above the packer
        assert!(tc(&[("bits", json!(2)), ("codebook", json!("lattice"))], 8).is_err());
        assert!(tc(&[("bits", json!(2)), ("alloc", json!("otc"))], 8).is_err());
        assert!(tc(&[("bits", json!(2)), ("alloc", json!("normal"))], 8).is_ok());
        assert!(tc(&[("bits", json!(2)), ("power", json!(0))], 8).is_err());
        assert!(tc(&[("bits", json!(2)), ("power", json!(1.5))], 8).is_ok());
        assert!(tc(&[("bits", json!(2))], 8).is_ok());
        assert!(tc(
            &[
                ("bits", json!(0.5)),
                ("codebook", json!("normal")),
                ("max_bits", json!(4))
            ],
            8
        )
        .is_ok());
    }

    /// TC scores exactly against its own (lossy) reconstruction: per-component ADC summed,
    /// then rotated back and re-centered.
    #[test]
    fn score_matches_reconstruction() {
        let v: Array2<f32> = math::gaussian(&mut math::seed(1), (60, 16));
        let q: Array2<f32> = math::gaussian(&mut math::seed(2), (8, 16));
        for cb in ["kmeans", "normal"] {
            let codec = tc(&[("bits", json!(2)), ("codebook", json!(cb))], 16).unwrap();
            let model = codec.fit(v.view(), None);
            let codes = codec.encode(&model, v.view());
            let r = refs(&codes);
            let recon = codec.reconstruct(&model, &r);
            assert_close(&codec.score(&model, q.view(), &r), &q.dot(&recon.t()), 1e-3);
        }
    }

    /// On a steep spectrum, spending the 2-bit average unevenly beats a uniform 2 bits per
    /// coordinate (`scalar`) at the same code length; both codebooks do.
    #[test]
    fn allocation_beats_uniform_scalar_on_a_steep_spectrum() {
        let v = with_variances(
            2000,
            &[64.0, 16.0, 4.0, 1.0, 0.25, 0.0625, 0.0156, 0.0039],
            3,
        );
        let scalar = crate::catalog::build("scalar", &params(&[("b", json!(2))]), 1, 8).unwrap();
        let uniform = mse(scalar.as_ref(), &v);
        for cb in ["kmeans", "normal"] {
            let codec = tc(&[("bits", json!(2)), ("codebook", json!(cb))], 8).unwrap();
            let model = codec.fit(v.view(), None);
            assert_eq!(codec.encode(&model, v.view())[0].len(), 2); // 16 bits, as scalar's
            let alloc = mse(&codec, &v);
            assert!(
                alloc < 0.5 * uniform,
                "{cb}: tc {alloc} vs scalar {uniform}"
            );
        }
    }
    #[test]
    fn fit_note_counts_the_allocated_widths() {
        let dim = 16;
        let variances: Vec<f32> = (0..dim).map(|j| 0.6f32.powi(j as i32)).collect();
        let v = with_variances(2000, &variances, 3);
        let codec = tc(&[("bits", json!(2))], dim).unwrap();
        let model = codec.fit(v.view(), None);
        let note = codec.fit_note(&model).unwrap();
        let widths = CastAlloc::widths(codec.0.stage_model(&model, ALLOC_STAGE));

        let mut read: Vec<u8> = Vec::new();
        for bin in note.strip_prefix("bits ").unwrap().split(' ') {
            let (b, n) = bin.split_once('×').unwrap();
            read.extend(std::iter::repeat_n(b.parse::<u8>().unwrap(), n.parse().unwrap()));
        }
        let mut sorted = widths.clone();
        sorted.sort_unstable();
        assert_eq!(read, sorted, "{note}");
        assert_eq!(widths.len(), dim);
        assert_eq!(widths.iter().map(|&b| b as usize).sum::<usize>(), 2 * dim);
    }
}
