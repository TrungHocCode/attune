//! Calibration against a real end-to-end bench (M3 slice 3).
//!
//! The roofline models ideal streaming and ideal compute. Real inference also
//! touches the KV cache, runs dequantisation kernels, pays attention
//! overhead, and rarely reaches the quoted FP32 peak. Rather than model every
//! term, slice 3 learns two scalar correction factors from one measured run:
//!
//! * `eta_mem = measured_tok_s / roofline_tok_s` — decode throughput is scaled
//!   by this factor.
//! * `eta_comp = roofline_prefill_ms / measured_ttft_ms` — prefill *latency*
//!   scales inversely, so the calibrated time is `raw_ms / eta_comp`.
//!
//! Both factors are clamped to [`MIN_ETA`]..=[`MAX_ETA`], so a bogus bench (or
//! a wildly different workload) cannot turn a report into nonsense. Decode can
//! model the KV cache when an architecture preset is supplied (see
//! [`crate::predict_decode_tps_with_kv`]); `eta_mem` still absorbs kernel
//! overhead and residual per-token traffic.
//!
//! **Do not reuse a pre-KV `eta_mem` across context sizes.** A factor fitted
//! before the KV term was modelled folds the KV read into `eta_mem`, so it is
//! only valid at the bench's context length; applying it to a larger `ctx`
//! double-counts (or hides) KV traffic. Re-fit against a bench run at the
//! target context.
//!
//! Everything here is pure: no I/O, no clock, no allocation beyond the error
//! strings. The CLI reads the bench JSON and feeds the numbers in.

use std::path::Path;

use attune_bench::BenchReport;

use crate::model::Quant;
use crate::report::CalibrationReport;
use crate::EstimateError;

/// Lower clamp for any fitted eta. A measured/predicted ratio below this is
/// more likely a broken measurement than a 20× error in the model.
pub const MIN_ETA: f64 = 0.05;
/// Upper clamp for any fitted eta. Symmetric guard for the other direction.
pub const MAX_ETA: f64 = 1.5;

/// Correction factors learned from a measured end-to-end run.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CalibratedInputs {
    /// Decode throughput correction: `measured_tok_s / roofline_tok_s`.
    pub eta_mem: f64,
    /// Prefill latency correction: `roofline_ms / measured_ttft_ms`. Applied
    /// as a divisor, because lower latency means a larger factor.
    pub eta_comp: f64,
}

impl CalibratedInputs {
    /// Neutral factors: predictions pass through unchanged.
    pub const NEUTRAL: Self = Self {
        eta_mem: 1.0,
        eta_comp: 1.0,
    };

    /// Fit both factors from the roofline and the measured values.
    ///
    /// Decode uses the throughput ratio directly. Prefill latency is inverted,
    /// so its factor is `predicted_ms / measured_ms`. Passing `None` for
    /// either TTFT side leaves `eta_comp` at the neutral `1.0` — a report can
    /// still be calibrated on decode when the bench did not time prefill.
    pub fn fit(
        roofline_decode_tps: f64,
        measured_decode_tps: f64,
        roofline_prefill_ms: Option<f64>,
        measured_ttft_ms: Option<f64>,
    ) -> Result<Self, EstimateError> {
        let eta_mem = fit_eta(roofline_decode_tps, measured_decode_tps)?;

        let eta_comp = match (roofline_prefill_ms, measured_ttft_ms) {
            (Some(predicted), Some(measured))
                if predicted.is_finite()
                    && predicted > 0.0
                    && measured.is_finite()
                    && measured > 0.0 =>
            {
                // Time is inverted: eta = predicted_ms / measured_ms, so
                // feeding `fit_eta` the measured value as "predicted" yields
                // the divisor `apply_prefill` expects.
                fit_eta(measured, predicted)?
            }
            _ => 1.0,
        };

        Ok(Self { eta_mem, eta_comp })
    }
}

/// Fit a throughput-style ratio `measured / predicted`, clamped to
/// [`MIN_ETA`]..=[`MAX_ETA`].
///
/// Returns [`EstimateError::InvalidCalibration`] when `predicted` is not a
/// finite positive number or `measured` is not finite. A finite non-positive
/// measurement is clamped to [`MIN_ETA`] rather than rejected, so a stalled
/// bench still produces a bounded (useless but safe) factor.
pub fn fit_eta(predicted: f64, measured: f64) -> Result<f64, EstimateError> {
    if !predicted.is_finite() || predicted <= 0.0 {
        return Err(EstimateError::InvalidCalibration(format!(
            "predicted value must be finite and > 0, got {predicted}"
        )));
    }
    if !measured.is_finite() {
        return Err(EstimateError::InvalidCalibration(format!(
            "measured value must be finite, got {measured}"
        )));
    }

    Ok((measured / predicted).clamp(MIN_ETA, MAX_ETA))
}

/// Whether a fitted eta sits exactly on a clamp bound, meaning the raw
/// ratio fell outside [`MIN_ETA`]..=[`MAX_ETA`].
///
/// An exact-bound eta is measure-zero for a genuine fit, so callers treat
/// it as "clamped, unreliable" and warn rather than silently trusting it.
/// (A truly broken measurement that lands exactly on the bound warns too —
/// harmless, since such a calibration deserves scrutiny anyway.)
pub fn clamped(eta: f64) -> bool {
    eta.is_finite() && (eta == MIN_ETA || eta == MAX_ETA)
}

/// Scale a decode throughput prediction by `eta_mem`.
///
/// Returns `0.0` for non-finite inputs instead of leaking `NaN` into a report.
pub fn apply_decode(raw_tps: f64, eta_mem: f64) -> f64 {
    if raw_tps.is_finite() && eta_mem.is_finite() {
        raw_tps * eta_mem
    } else {
        0.0
    }
}

/// Scale a prefill latency prediction by `eta_comp`.
///
/// Prefill *time* scales inversely with the correction factor:
/// `calibrated = raw / eta`. Returns `0.0` for non-finite inputs or a
/// non-positive factor.
pub fn apply_prefill(raw_ms: f64, eta_comp: f64) -> f64 {
    if raw_ms.is_finite() && eta_comp.is_finite() && eta_comp > 0.0 {
        raw_ms / eta_comp
    } else {
        0.0
    }
}

/// Parse the text of a saved bench report.
///
/// `attune bench --save` writes a bare [`BenchReport`] when it runs the
/// kernels only, but the `--model` path wraps it in `{ "llama": …, "bench": … }`
/// so the probe block stays alongside the measurements. Accept both shapes: a
/// consumer should not have to know which mode produced the file.
///
/// Pure (no file I/O): the CLI owns reading the path and adding context.
pub fn parse_bench_report(text: &str) -> Result<BenchReport, serde_json::Error> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let value: serde_json::Value = serde_json::from_str(text)?;
    let candidate = value.get("bench").unwrap_or(&value);
    serde_json::from_value(candidate.clone())
}

/// One calibration fitted from a bench report, reusable across a whole sweep.
///
/// `attune estimate` fits and applies in one step per report. `attune tune`
/// (M4 slice 5) needs the opposite order: fit **once** against a reference
/// roofline, then apply the same `eta_mem` / `eta_comp` to every ranked config
/// so the grid is scaled consistently instead of being re-fitted per point.
///
/// [`BenchCalibration::fit`] performs the fit and keeps the measured values
/// plus the bench prompt length; [`BenchCalibration::report_for`] applies them
/// to one roofline prediction and returns the same [`CalibrationReport`] shape
/// `attune estimate` emits (including cross-workload warnings).
#[derive(Debug, Clone, PartialEq)]
pub struct BenchCalibration {
    /// The fitted factors.
    pub inputs: CalibratedInputs,
    /// Decode throughput the bench measured, in tokens/second.
    pub measured_decode_tps: f64,
    /// TTFT the bench measured, in milliseconds; `None` when the e2e block
    /// carried no usable prefill timing.
    pub measured_ttft_ms: Option<f64>,
    /// Prompt length llama.cpp actually processed, echoed into the
    /// cross-workload prompt warning.
    pub bench_prompt_tokens: u64,
}

impl BenchCalibration {
    /// Fit both factors from a bench report and a reference roofline.
    ///
    /// Decode uses `eta_mem = measured / roofline`; prefill latency is
    /// inverted (see [`CalibratedInputs::fit`]). A missing or unusable `e2e`
    /// block is an expected condition and returns
    /// [`EstimateError::CalibrationUnavailable`] — never a panic.
    pub fn fit(
        bench: &BenchReport,
        roofline_decode_tps: f64,
        roofline_prefill_ms: Option<f64>,
        path: &Path,
    ) -> Result<Self, EstimateError> {
        let e2e = bench.e2e.as_ref().ok_or_else(|| {
            EstimateError::CalibrationUnavailable(format!(
                "{} has no e2e block; run `attune bench --model <gguf> --save <PATH>` first",
                path.display()
            ))
        })?;

        if !e2e.tok_s.is_finite() || e2e.tok_s <= 0.0 {
            return Err(EstimateError::CalibrationUnavailable(format!(
                "{} has no usable e2e decode rate (tok_s={}); rerun the bench with --model",
                path.display(),
                e2e.tok_s,
            )));
        }

        let measured_ttft_ms = if e2e.ttft_ms.is_finite() && e2e.ttft_ms > 0.0 {
            Some(e2e.ttft_ms)
        } else {
            None
        };
        let inputs = CalibratedInputs::fit(
            roofline_decode_tps,
            e2e.tok_s,
            roofline_prefill_ms,
            measured_ttft_ms,
        )?;

        Ok(Self {
            inputs,
            measured_decode_tps: e2e.tok_s,
            measured_ttft_ms,
            bench_prompt_tokens: e2e.prompt_tokens,
        })
    }

    /// Apply the fitted factors to one roofline prediction.
    ///
    /// `estimate_prompt_tokens` is the prompt length this prediction models
    /// (for `attune tune` that is the prompt length clamped to the config's
    /// `n_ctx`). A quant or prompt mismatch, or an eta sitting
    /// exactly on a clamp bound, becomes a `warnings` entry instead of a
    /// silent mis-calibration.
    pub fn report_for(
        &self,
        roofline_decode_tps: f64,
        roofline_prefill_ms: Option<f64>,
        bench_quant: Option<Quant>,
        estimate_quant: Quant,
        estimate_prompt_tokens: u64,
    ) -> CalibrationReport {
        let calibrated_decode_tps = apply_decode(roofline_decode_tps, self.inputs.eta_mem);
        let calibrated_prefill_ms_ttft = match (self.measured_ttft_ms, roofline_prefill_ms) {
            (Some(_), Some(raw_ms)) => Some(apply_prefill(raw_ms, self.inputs.eta_comp)),
            _ => None,
        };

        let mut warnings = Vec::new();
        if let Some(bench_quant) = bench_quant {
            if bench_quant != estimate_quant {
                warnings.push(format!(
                    "eta from {bench_quant} applied to {estimate_quant}"
                ));
            }
        }
        if self.bench_prompt_tokens != estimate_prompt_tokens {
            warnings.push(format!(
                "prompt mismatch {} vs {}",
                self.bench_prompt_tokens, estimate_prompt_tokens
            ));
        }
        if clamped(self.inputs.eta_mem)
            || (self.measured_ttft_ms.is_some() && clamped(self.inputs.eta_comp))
        {
            warnings.push("eta clamped, unreliable".to_string());
        }

        CalibrationReport {
            inputs: self.inputs,
            measured_decode_tps: self.measured_decode_tps,
            calibrated_decode_tps,
            measured_ttft_ms: self.measured_ttft_ms,
            calibrated_prefill_ms_ttft,
            warnings,
        }
    }
}

/// Fit and apply a bench calibration to one roofline prediction.
///
/// A thin composition of [`BenchCalibration::fit`] and
/// [`BenchCalibration::report_for`], kept as the one call `attune estimate`
/// needs. `attune tune` uses the two steps directly so it can fit once and
/// apply to every ranked config.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_with_bench(
    bench: &BenchReport,
    roofline_decode_tps: f64,
    roofline_prefill_ms: f64,
    path: &Path,
    bench_quant: Option<Quant>,
    estimate_quant: Quant,
    estimate_prompt_tokens: u64,
) -> Result<CalibrationReport, EstimateError> {
    let fit = BenchCalibration::fit(bench, roofline_decode_tps, Some(roofline_prefill_ms), path)?;
    Ok(fit.report_for(
        roofline_decode_tps,
        Some(roofline_prefill_ms),
        bench_quant,
        estimate_quant,
        estimate_prompt_tokens,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BENCH_JSON: &str = r#"{
        "schema": "attune-bench/1",
        "mode": "quick",
        "bandwidth": { "read_gbps": 29.1, "buffer_mib": 256, "threads": 4, "reps": 5 }
    }"#;

    #[test]
    fn parses_bench_report_with_utf8_bom() {
        for text in [
            BENCH_JSON.to_string(),
            format!(r#"{{"llama": {{}}, "bench": {BENCH_JSON}}}"#),
        ] {
            let expected = parse_bench_report(&text).expect("parse bench report");
            for prefix in ["\u{feff}", "\u{feff}\r\n"] {
                let parsed = parse_bench_report(&format!("{prefix}{text}"))
                    .expect("parse bench report with BOM");
                assert_eq!(parsed, expected);
            }
        }
    }

    #[test]
    fn rejects_invalid_bench_json_with_bom() {
        for text in [
            "\u{feff}".to_string(),
            "\u{feff}{".to_string(),
            format!("\u{feff}\u{feff}{BENCH_JSON}"),
            format!(" \u{feff}{BENCH_JSON}"),
        ] {
            assert!(parse_bench_report(&text).is_err(), "accepted {text:?}");
        }
    }

    /// Relative error in percent, the shape the M3 acceptance gate uses.
    fn rel_err_pct(predicted: f64, measured: f64) -> f64 {
        (predicted - measured).abs() / measured * 100.0
    }

    #[test]
    fn canned_fixture_fits_the_documented_eta() {
        // The slice-3 fixture: 20 GB/s × 135M at the old 0.6 B/param
        // approximation predicts 246.9 tok/s; the measured e2e run gives
        // 55.6 tok/s, so eta = 55.6 / 246.9 ≈ 0.2252.
        let eta = fit_eta(246.9, 55.6).expect("valid fixture");
        assert!((eta - 0.225).abs() < 0.001, "got {eta}");
    }

    #[test]
    fn calibrated_prediction_is_exact_on_the_fixture() {
        let predicted = 246.9;
        let measured = 55.6;
        let eta = fit_eta(predicted, measured).expect("valid fixture");
        let calibrated = apply_decode(predicted, eta);
        // Calibrated = predicted × (measured / predicted) = measured, so the
        // residual is pure floating-point noise.
        assert!(rel_err_pct(calibrated, measured) < 1e-9, "got {calibrated}");
    }

    #[test]
    fn uncalibrated_vs_measured_uses_the_acceptance_bound_pattern() {
        // A roofline that lands within the M3 uncalibrated acceptance bound
        // (<25%) needs no rescue...
        let close = rel_err_pct(60.0, 55.6);
        assert!(close < 25.0, "close prediction error {close}%");

        // ...while the canned fixture is intentionally outside it, which is
        // exactly why slice 3 adds calibration.
        let stale = rel_err_pct(246.9, 55.6);
        assert!(stale > 25.0, "fixture should need calibration: {stale}%");
    }

    #[test]
    fn kv_aware_roofline_refits_a_stale_eta_toward_one() {
        use crate::model::{kv_bytes_per_token, Arch, Quant};
        use crate::roofline::{predict_decode_tps, predict_decode_tps_with_kv};

        // Synthetic 30-layer / 5-KV-head / head_dim-64 shape, matching the
        // issue's 135M fixture (~180.5 tok/s at 2k ctx on 29.1 GB/s).
        let arch = Arch {
            name: "test-135m-kv",
            n_layer: 30,
            n_kv_heads: 5,
            head_dim: 64,
            kv_layers: None,
        };
        let bpp = Quant::Q4_K_M.bytes_per_param();
        let kv_aware =
            predict_decode_tps_with_kv(135_000_000, bpp, 29.1, kv_bytes_per_token(&arch), 2048)
                .expect("kv-aware prediction");
        let weights_only =
            predict_decode_tps(135_000_000, bpp, 29.1).expect("weights-only prediction");

        let re_fitted = fit_eta(kv_aware, 148.0).expect("valid fixture");
        let stale = fit_eta(weights_only, 148.0).expect("valid fixture");

        // The measured 148 tok/s sits much closer to the KV-aware roofline:
        // eta moves from ~0.42 to ~0.82 (inside 0.5..1.0, not pinned exactly).
        assert!(re_fitted > 0.5 && re_fitted < 1.0, "eta {re_fitted}");
        assert!((re_fitted - 0.82).abs() < 0.03, "eta {re_fitted}");
        assert!(re_fitted > stale, "KV-aware {re_fitted} vs stale {stale}");
    }

    #[test]
    fn fit_eta_clamps_both_ends() {
        // Measured far below the model → floor.
        assert_eq!(fit_eta(1000.0, 1.0).expect("valid"), MIN_ETA);
        // Measured far above the model → ceiling.
        assert_eq!(fit_eta(1.0, 1000.0).expect("valid"), MAX_ETA);
        // A finite zero measurement clamps rather than errors.
        assert_eq!(fit_eta(100.0, 0.0).expect("valid"), MIN_ETA);
    }

    #[test]
    fn fit_eta_rejects_bad_predictions() {
        for predicted in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    fit_eta(predicted, 55.6),
                    Err(EstimateError::InvalidCalibration(_))
                ),
                "predicted {predicted} should be rejected"
            );
        }
    }

    #[test]
    fn fit_eta_rejects_non_finite_measurements() {
        for measured in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                fit_eta(246.9, measured).is_err(),
                "measured {measured} should be rejected"
            );
        }
    }

    #[test]
    fn clamped_flags_exact_bounds_only() {
        assert!(clamped(MIN_ETA));
        assert!(clamped(MAX_ETA));
        assert!(!clamped(0.42));
        assert!(!clamped(1.0));
        assert!(!clamped(f64::NAN));
        assert!(!clamped(f64::INFINITY));
    }

    #[test]
    fn fit_combines_decode_and_inverted_prefill() {
        // Decode: 50 / 100 = 0.5.
        // Prefill: predicted 200 ms / measured 400 ms = 0.5.
        let inputs = CalibratedInputs::fit(100.0, 50.0, Some(200.0), Some(400.0))
            .expect("valid calibration");
        assert!((inputs.eta_mem - 0.5).abs() < 1e-12);
        assert!((inputs.eta_comp - 0.5).abs() < 1e-12);
    }

    #[test]
    fn fit_uses_neutral_eta_comp_when_ttft_is_missing() {
        let inputs =
            CalibratedInputs::fit(100.0, 50.0, Some(200.0), None).expect("valid calibration");
        assert_eq!(inputs.eta_mem, 0.5);
        assert_eq!(inputs.eta_comp, CalibratedInputs::NEUTRAL.eta_comp);

        let zero_ttft =
            CalibratedInputs::fit(100.0, 50.0, Some(200.0), Some(0.0)).expect("valid calibration");
        assert_eq!(zero_ttft.eta_comp, 1.0);
    }

    #[test]
    fn apply_decode_is_a_plain_scale() {
        assert!((apply_decode(246.9, 0.225) - 55.5525).abs() < 1e-9);
        assert_eq!(apply_decode(f64::NAN, 1.0), 0.0);
        assert_eq!(apply_decode(1.0, f64::INFINITY), 0.0);
    }

    #[test]
    fn apply_prefill_divides_by_eta() {
        // Half the latency means the factor is 2 and the prediction shrinks.
        assert!((apply_prefill(200.0, 2.0) - 100.0).abs() < 1e-12);
        assert!((apply_prefill(100.0, 0.5) - 200.0).abs() < 1e-12);
        assert_eq!(apply_prefill(100.0, 0.0), 0.0);
        assert_eq!(apply_prefill(f64::NAN, 1.0), 0.0);
    }
}
