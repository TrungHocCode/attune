//! `attune estimate` — roofline prediction (M3 slices 1-4).
//!
//! Thin CLI: parse the model/quant strings, resolve the hardware inputs, call
//! the library, and render either the JSON contract or the human lines. With
//! no overrides the bandwidth comes from the same quick probe as
//! `attune bench --quick` and the FP32 peak comes from `attune-hal`; if the
//! CPU exposes no usable theoretical peak the CLI asks for `--gflops` instead
//! of guessing.
//!
//! Slice 3 adds `--bench-json <PATH>` + `--calibrate`: the saved bench report
//! (either a bare [`BenchReport`] or the `{ "bench": … }` envelope written by
//! `attune bench --model --save`) supplies the measured e2e `tok_s` / TTFT,
//! and the library fits `eta_mem` / `eta_comp` from them.
//!
//! Slice 4 adds confidence intervals and multi-config compares. A comma
//! separated `--quant` produces one report per format (a bare report when only
//! one format is named, so the single-quant contract is unchanged). Intervals
//! come from the full bench read-kernel spread `(best - median) / median` when
//! a full `--bench-json` is supplied, or from an explicit `--spread-pct`; the
//! quick probe cannot supply a spread, so those bounds stay `None` with the
//! reason recorded in `confidence.method`. All math lives in
//! `attune-estimate`; this file only wires flags to it.

use std::fs;
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use attune_bench::{run_quick, BandwidthReport, BenchReport};
use attune_estimate::{
    calibrate_with_bench, classify, compute_buffer_bytes, decode_ai, decode_weight_bytes,
    gpu_bandwidth_gbps, kv_filled_tokens, max_gpu_layers, offload_layers, parse_bench_report,
    parse_quants, predict_decode_tps_from_bytes, predict_prefill_ms, predict_split_decode_tps,
    ridge_ai, spread_pct_from_stats, weight_bytes_for, ComputeBufferSource, Confidence,
    EstimateError, EstimateInputs, EstimateReport, GgufProbe, GpuPlanInfo, HwInputs,
    MultiEstimateReport, Quant, RamFit, SplitInputs, VramFit, GPU_DECODE_EFFICIENCY,
    GPU_RESIDENT_WEIGHT_FRACTION,
};
use attune_hal::cpu::{theoretical_fp32_gflops, BASELINE_CLOCK_GHZ};
use attune_hal::HardwareInfo;

use super::model::{resolve_model, ModelResolution};
use super::tune::{TuneDevice, GPU_FIX_HINT, GPU_PREFILL_TFLOPS};

/// Resolved FP32 peak plus the detected max clock it came from.
struct ComputeResolution {
    gflops: f64,
    /// Max CPU clock in GHz, or 0.0 when the user supplied `--gflops` (the
    /// override skips detection) or no clock could be read.
    clock_ghz: f64,
    /// True when the peak fell back to [`BASELINE_CLOCK_GHZ`] because the
    /// clock is unknown. The warning in [`CLOCK_FALLBACK_WARNING`] must be
    /// surfaced then — a silent baseline once skewed TTFT 2.5x.
    clock_fallback: bool,
}

/// Warning attached to every report (pretty + JSON) built on the 1 GHz
/// baseline fallback.
pub const CLOCK_FALLBACK_WARNING: &str =
    "clock unknown, assuming 1 GHz baseline — pass --gflops for real numbers";

/// Peak from the 1 GHz baseline for CPUs whose clock is unknown but whose
/// SIMD path is known. `None` when even the baseline yields nothing (no FMA
/// path), in which case the caller keeps the loud `--gflops` error.
fn baseline_peak(physical_cores: u32, simd_flags: &[String]) -> Option<f64> {
    let peak = theoretical_fp32_gflops(physical_cores, simd_flags, BASELINE_CLOCK_GHZ);
    (peak.is_finite() && peak > 0.0).then_some(peak)
}

/// Resolve the FP32 peak: explicit override first, then the HAL estimate
/// (cores × SIMD path × detected max clock), then the 1 GHz baseline with a
/// loud warning when only the clock is missing, then a clean error naming
/// the fix when not even the baseline applies (no FMA SIMD path).
fn resolve_compute(gflops: Option<f64>) -> Result<ComputeResolution> {
    match gflops {
        Some(value) => Ok(ComputeResolution {
            gflops: value,
            clock_ghz: 0.0,
            clock_fallback: false,
        }),
        None => {
            let hw = HardwareInfo::detect()?;
            let theoretical = hw.cpu.theoretical_fp32_gflops;
            if theoretical.is_finite() && theoretical > 0.0 {
                Ok(ComputeResolution {
                    gflops: theoretical,
                    clock_ghz: hw.cpu.clock_ghz,
                    clock_fallback: false,
                })
            } else if let Some(peak) = baseline_peak(hw.cpu.physical_cores, &hw.cpu.simd_flags) {
                Ok(ComputeResolution {
                    gflops: peak,
                    clock_ghz: BASELINE_CLOCK_GHZ,
                    clock_fallback: true,
                })
            } else {
                Err(anyhow!(
                    "cannot derive an FP32 peak from this CPU (unknown clock or no FMA SIMD path); pass --gflops <GFLOPS>"
                ))
            }
        }
    }
}

/// Compute ceiling for quantized prefill: the saved bench report's int8 block
/// when it has one, else a live quick int8 probe (about 0.4 s). `None` when the
/// probe fails, which keeps the FP32 ceiling. Callers skip this for an explicit
/// `--gflops` so the user's number stays authoritative.
pub(super) fn measured_int8_gops(bench: Option<&BenchReport>) -> Option<f64> {
    let result = match bench.and_then(|b| b.int8) {
        Some(result) => result,
        None => attune_bench::int8::quick_int8().ok()?,
    };
    (result.int8_gops.is_finite() && result.int8_gops > 0.0).then_some(result.int8_gops)
}

/// Resolved bandwidth plus the spread used for confidence intervals.
struct BandwidthResolution {
    gbps: f64,
    /// Measured (or explicit) half-spread in percent, or `None` when no
    /// KernelStats are available.
    spread_pct: Option<f64>,
    /// Human-readable provenance for `spread_pct`, including why it is
    /// unavailable.
    method: String,
}

/// Read the confidence spread from a saved full bench report.
///
/// Only a `Full` bandwidth report carries a median *and* a best sample; the
/// quick report is best-of-reps only, so it cannot produce a spread.
fn spread_from_bench(bench: &BenchReport) -> Option<f64> {
    match bench.bandwidth.as_ref()? {
        BandwidthReport::Full(full) => spread_pct_from_stats(&full.read),
        BandwidthReport::Quick(_) => None,
    }
}

/// Resolve bandwidth: explicit override first, then the M2 quick probe.
///
/// The spread source is independent of the bandwidth source: an explicit
/// `--spread-pct` wins, then a full `--bench-json` read-kernel spread. A
/// quick probe or a bare `--bandwidth-gbps` override has no KernelStats, so
/// the interval stays unavailable and `method` says why.
fn resolve_bandwidth(
    bandwidth_gbps: Option<f64>,
    spread_pct: Option<f64>,
    bench: Option<&BenchReport>,
) -> Result<BandwidthResolution> {
    let gbps = match bandwidth_gbps {
        Some(value) => value,
        None => {
            let report = run_quick().context("failed to measure memory bandwidth")?;
            match report.bandwidth.as_ref() {
                Some(BandwidthReport::Quick(read)) => read.read_gbps,
                Some(BandwidthReport::Full(full)) => full.read.median_gbps,
                None => return Err(anyhow!("quick bandwidth probe returned no result")),
            }
        }
    };

    let (spread_pct, method) = if let Some(pct) = spread_pct {
        if !pct.is_finite() || pct < 0.0 || pct >= 100.0 {
            return Err(anyhow!(
                "--spread-pct must be a finite number >= 0 and < 100"
            ));
        }
        (Some(pct), "explicit --spread-pct".to_string())
    } else if let Some(bench) = bench {
        match spread_from_bench(bench) {
            Some(pct) => (
                Some(pct),
                "the --bench-json read kernel (best-median)/median".to_string(),
            ),
            None => (
                None,
                "unavailable: --bench-json has no median/best read spread; pass --spread-pct"
                    .to_string(),
            ),
        }
    } else if bandwidth_gbps.is_some() {
        (
            None,
            "unavailable: --bandwidth-gbps has no measured spread; pass --spread-pct or a full --bench-json"
                .to_string(),
        )
    } else {
        (
            None,
            "unavailable: the quick bandwidth probe reports no spread; pass --spread-pct or a full --bench-json"
                .to_string(),
        )
    };

    Ok(BandwidthResolution {
        gbps,
        spread_pct,
        method,
    })
}

/// Largest context `estimate` assumes when `--ctx` is omitted.
///
/// `tune`/`run` plan for a few thousand tokens; estimating every model at its
/// documented maximum (262144 on some) fabricated multi-GB KV "OOM" notices
/// for models that happily run at the tuned window.
pub const DEFAULT_CTX: u32 = 4096;

/// Resolve the context window for KV sizing.
///
/// Rule (documented in the CLI help): an explicitly passed `--ctx` always
/// wins; otherwise the model's documented maximum is capped at
/// [`DEFAULT_CTX`]; a source with no maximum uses the cap. The chosen value is
/// echoed in `inputs.ctx` and the model maximum in `inputs.ctx_max`.
fn resolve_ctx(explicit: Option<u32>, source_max: Option<u32>) -> u32 {
    explicit
        .or_else(|| source_max.map(|max| max.min(DEFAULT_CTX)))
        .unwrap_or(DEFAULT_CTX)
}

/// The `Ctx:` line printed when `--ctx` was omitted.
fn format_ctx_default(ctx: u32, ctx_max: Option<u32>) -> String {
    match ctx_max {
        Some(max) => format!("{ctx} (default; model max {max}, pass --ctx to change)"),
        None => format!("{ctx} (default; model max unknown, pass --ctx to change)"),
    }
}

// Model resolution (`--model` / `--params`) is shared with `attune tune`;
// see `super::model::resolve_model` for the priority order and the one place
// that decides where facts come from.

/// Best-effort available RAM for the OOM check. `None` when the HAL cannot
/// read it (0), in which case the report simply omits `ram_fit` rather than
/// claiming an OOM from unknown numbers.
fn detect_available_ram_bytes() -> Option<f64> {
    attune_hal::memory::detect()
        .ok()
        .map(|memory| memory.available_bytes as f64)
        .filter(|bytes| bytes.is_finite() && *bytes > 0.0)
}

/// Read and parse `--bench-json`.
///
/// Parsing (bare report or `{ "bench": … }` envelope) and the calibration
/// math live in `attune-estimate`; this wrapper only adds file/path context.
fn load_bench_report(path: &Path) -> Result<BenchReport> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read --bench-json {}", path.display()))?;
    parse_bench_report(&text)
        .with_context(|| format!("failed to load --bench-json {}", path.display()))
}

/// Everything shared by every config in one `estimate` invocation.
struct ReportContext<'a> {
    label: &'a str,
    params: u64,
    /// Routed-expert count for a sparse MoE; decode traffic and prefill use
    /// it, the RAM/VRAM fit keeps `params`.
    active_params: Option<u64>,
    prompt_tokens: u64,
    gen_tokens: u64,
    /// GGUF file size; replaces the nominal weight bytes when present.
    weight_bytes: Option<u64>,
    /// Context length used for KV sizing (already resolved).
    ctx: u32,
    /// Model transformer layer count, when the source knew it (GPU plan).
    n_layers: Option<u32>,
    /// Documented maximum context of the model source, when it had one.
    ctx_max: Option<u32>,
    /// Resolved KV shape name (`gguf`, `hf-config`, a catalog/preset name),
    /// echoed in `inputs.arch`.
    arch: Option<&'a str>,
    /// Bytes of KV cache read per generated token; 0 when the arch is unknown.
    kv_per_token: f64,
    hw: HwInputs,
    /// Max CPU clock behind `hw.flops_gflops`; 0.0 for an explicit override.
    clock_ghz: f64,
    /// Available RAM for the OOM check, when detection succeeded.
    ram_avail_bytes: Option<f64>,
    spread_pct: Option<f64>,
    spread_method: &'a str,
}

/// Build one config's report by calling the pure `attune-estimate` math.
fn build_report(ctx: &ReportContext<'_>, quant: Quant) -> Result<EstimateReport, EstimateError> {
    let weight_bytes = weight_bytes_for(ctx.params, quant, ctx.weight_bytes);
    // Decode streams only the routed experts of a sparse MoE, never the whole
    // file; dense models get exactly `weight_bytes` back.
    let decode_bytes = decode_weight_bytes(ctx.params, ctx.active_params, quant, ctx.weight_bytes);
    let bytes_per_param = weight_bytes / ctx.params as f64;
    // Decode reads the expected filled KV; RAM fit below uses the full window.
    let decode_tps = predict_decode_tps_from_bytes(
        decode_bytes,
        ctx.hw.bw_gbps,
        ctx.kv_per_token,
        kv_filled_tokens(ctx.prompt_tokens, ctx.gen_tokens, ctx.ctx),
    )?;
    let prefill_ms_ttft =
        ctx.hw
            .predict_prefill_ms(ctx.compute_params(), ctx.prompt_tokens, quant)?;
    let ai_star = ridge_ai(ctx.hw.flops_gflops, ctx.hw.bw_gbps)?;
    let workload_ai = decode_ai(bytes_per_param)?;
    let (bottleneck, margin_pct) = classify(workload_ai, ai_star);

    let mut report = EstimateReport::new(ctx.label, quant, decode_tps)
        .with_inputs(EstimateInputs {
            bw_gbps: ctx.hw.bw_gbps,
            gflops: ctx.hw.flops_gflops,
            clock_ghz: ctx.clock_ghz,
            arch: ctx.arch.map(str::to_string),
            ctx: Some(ctx.ctx),
            ctx_max: ctx.ctx_max,
            int8_gops: ctx.hw.int8_gops,
            device: Some("cpu".to_string()),
        })
        .with_prefill_ms(prefill_ms_ttft)
        .with_ridge(ai_star, margin_pct)
        .with_bottleneck(bottleneck);

    // Weights + KV must fit in RAM before tok/s means anything. Sizing lives
    // in `attune-estimate`; the CLI only supplies the detected available RAM.
    if let Some(avail_bytes) = ctx.ram_avail_bytes {
        if let Some(ram_fit) = RamFit::new(
            weight_bytes,
            ctx.kv_per_token * f64::from(ctx.ctx),
            avail_bytes,
        ) {
            report = report.with_ram_fit(ram_fit);
        }
    }

    let mut report = match ctx.spread_pct {
        Some(spread) => report
            .with_intervals(spread)
            .with_confidence(Confidence::measured(spread, ctx.spread_method)),
        None => report.with_confidence(Confidence::unavailable(ctx.spread_method)),
    };
    if let Some(note) = moe_note(ctx.params, ctx.active_params) {
        report = report.with_warning(note);
    }
    Ok(report)
}

impl ReportContext<'_> {
    /// Parameters the compute-bound prefill term uses: the active (routed)
    /// count for a sparse MoE, the total otherwise.
    fn compute_params(&self) -> u64 {
        attune_estimate::working_params(self.params, self.active_params)
    }
}

/// One notice explaining an MoE prediction, `None` for dense models.
fn moe_note(params: u64, active: Option<u64>) -> Option<String> {
    let active = active.filter(|&active| active > 0 && active < params)?;
    Some(format!(
        "MoE: {:.2}B of {:.2}B parameters are active per token; decode and prefill use the \
         active count, RAM/VRAM fit keeps every expert",
        active as f64 / 1e9,
        params as f64 / 1e9
    ))
}

/// Detected GPU facts an estimate needs: a device to plan for and its
/// effective VRAM bandwidth.
#[derive(Debug, Clone, PartialEq)]
struct GpuFacts {
    name: String,
    vram_free_bytes: u64,
    /// Theoretical table bandwidth × [`GPU_DECODE_EFFICIENCY`].
    vram_gbps: f64,
}

/// Resolve the GPU for `--device`, mirroring `tune`'s selection semantics.
///
/// `cpu` never detects anything. For `gpu`, a missing adapter or unknown
/// bandwidth is a hard error carrying [`GPU_FIX_HINT`]; `auto` degrades to the
/// CPU with a note instead. The note is returned separately so the caller can
/// keep it in both JSON warnings and the human output.
fn resolve_gpu_facts(requested: TuneDevice) -> Result<(Option<GpuFacts>, Option<String>)> {
    if requested == TuneDevice::Cpu {
        return Ok((None, None));
    }
    let devices = attune_hal::gpu::detect().devices;
    choose_gpu_facts(requested, &devices)
}

/// Pure device selection for [`resolve_gpu_facts`], testable without a GPU.
fn choose_gpu_facts(
    requested: TuneDevice,
    devices: &[attune_hal::GpuDevice],
) -> Result<(Option<GpuFacts>, Option<String>)> {
    debug_assert_ne!(requested, TuneDevice::Cpu);
    let found = devices.iter().find(|device| {
        matches!(device.vendor.as_str(), "nvidia" | "amd") && device.vram_free_bytes.is_some()
    });
    let Some(device) = found else {
        return if requested == TuneDevice::Gpu {
            Err(anyhow!("no GPU detected\n{GPU_FIX_HINT}"))
        } else {
            Ok((
                None,
                Some("auto: no usable GPU detected, predicting CPU".to_string()),
            ))
        };
    };
    let vram_free_bytes = device.vram_free_bytes.unwrap_or(0);
    let Some(theoretical) = gpu_bandwidth_gbps(&device.name) else {
        return if requested == TuneDevice::Gpu {
            Err(anyhow!(
                "GPU {}: bandwidth unknown\n{GPU_FIX_HINT}",
                device.name
            ))
        } else {
            Ok((
                None,
                Some(format!(
                    "GPU {}: bandwidth unknown, CPU only (run `attune bench --model <file> --device gpu` to calibrate)",
                    device.name
                )),
            ))
        };
    };
    Ok((
        Some(GpuFacts {
            name: device.name.clone(),
            vram_free_bytes,
            vram_gbps: theoretical * GPU_DECODE_EFFICIENCY,
        }),
        None,
    ))
}

/// Build a GPU/CPU split prediction for one quant.
///
/// Decode uses the split roofline in `attune-estimate`; TTFT uses the same
/// `2 × params × prompt / FLOPS` prefill math as `tune`, with the direct
/// `llama-bench` TFLOP/s when a `--bench-json` measured it. The VRAM fit is
/// attached so the report shows `free − needed` instead of a silent layer
/// count.
fn build_gpu_report(
    ctx: &ReportContext<'_>,
    quant: Quant,
    gpu: &GpuFacts,
    bench: Option<&BenchReport>,
) -> Result<EstimateReport, EstimateError> {
    let n_layers = ctx.n_layers.ok_or_else(|| {
        EstimateError::InvalidModel(
            "model layer count unknown; pass --arch or a GGUF with block_count for a GPU prediction"
                .to_string(),
        )
    })?;
    let weight_bytes = weight_bytes_for(ctx.params, quant, ctx.weight_bytes);
    // VRAM must hold every expert (the `max_gpu_layers` plan below uses the
    // whole file); the decode split only streams the active share.
    let decode_bytes = decode_weight_bytes(ctx.params, ctx.active_params, quant, ctx.weight_bytes);
    let kv_total_bytes = ctx.kv_per_token * f64::from(ctx.ctx);
    let gpu_block = bench.and_then(|bench| bench.gpu.as_ref());
    let measured_compute = gpu_block.and_then(|gpu| gpu.compute_buffer_bytes);
    let compute = compute_buffer_bytes(ctx.ctx, measured_compute);
    let gpu_layers = max_gpu_layers(
        weight_bytes,
        n_layers,
        kv_total_bytes,
        compute,
        gpu.vram_free_bytes,
    );
    if gpu_layers == 0 {
        return Err(EstimateError::BadHw(format!(
            "model does not fit in {:.1} GB of free VRAM even with one layer (weights {:.1} GB, KV {:.1} GB)",
            gpu.vram_free_bytes as f64 / 1e9,
            weight_bytes / 1e9,
            kv_total_bytes / 1e9,
        )));
    }
    let measured_tflops =
        gpu_block.and_then(|gpu| gpu.measured_prefill_tflops(ctx.compute_params()));
    let prefill_tflops = measured_tflops.unwrap_or(GPU_PREFILL_TFLOPS);
    let decode_tps = predict_split_decode_tps(&SplitInputs {
        weight_bytes: decode_bytes,
        n_layers,
        gpu_layers,
        kv_bytes: ctx.kv_per_token
            * f64::from(kv_filled_tokens(ctx.prompt_tokens, ctx.gen_tokens, ctx.ctx)),
        vram_gbps: gpu.vram_gbps,
        ram_gbps: ctx.hw.bw_gbps,
    })?;
    let prefill_ms_ttft = predict_prefill_ms(
        ctx.compute_params(),
        ctx.prompt_tokens,
        prefill_tflops * 1e3,
    )?;
    let flops_gflops = prefill_tflops * 1e3;
    let ai_star = ridge_ai(flops_gflops, gpu.vram_gbps)?;
    let workload_ai = decode_ai(weight_bytes / ctx.params as f64)?;
    let (bottleneck, margin_pct) = classify(workload_ai, ai_star);

    let mut report = EstimateReport::new(ctx.label, quant, decode_tps)
        .with_inputs(EstimateInputs {
            bw_gbps: gpu.vram_gbps,
            gflops: flops_gflops,
            clock_ghz: 0.0,
            arch: ctx.arch.map(str::to_string),
            ctx: Some(ctx.ctx),
            ctx_max: ctx.ctx_max,
            int8_gops: None,
            device: Some("gpu".to_string()),
        })
        .with_prefill_ms(prefill_ms_ttft)
        .with_ridge(ai_star, margin_pct)
        .with_bottleneck(bottleneck)
        .with_gpu_plan(GpuPlanInfo {
            name: gpu.name.clone(),
            vram_free_bytes: gpu.vram_free_bytes,
            vram_gbps: gpu.vram_gbps,
            gpu_layers,
            offloadable_layers: offload_layers(n_layers),
            prefill_tflops,
            prefill_measured: measured_tflops.is_some(),
        });

    // Host RAM only keeps the embedding table, the CPU layers and their KV.
    let frac =
        f64::from(gpu_layers.min(offload_layers(n_layers))) / f64::from(offload_layers(n_layers));
    let host_weight_bytes = weight_bytes * (1.0 - GPU_RESIDENT_WEIGHT_FRACTION * frac);
    let host_kv_bytes = kv_total_bytes * (1.0 - frac);
    if let Some(avail_bytes) = ctx.ram_avail_bytes {
        if let Some(ram_fit) = RamFit::new(host_weight_bytes, host_kv_bytes, avail_bytes) {
            report = report.with_ram_fit(ram_fit);
        }
    }
    let source = if measured_compute.is_some_and(|bytes| bytes.is_finite() && bytes > 0.0) {
        ComputeBufferSource::Measured
    } else {
        ComputeBufferSource::Estimated
    };
    if let Some(vram_fit) = VramFit::new(
        weight_bytes,
        n_layers,
        gpu_layers,
        kv_total_bytes,
        compute,
        source,
        gpu.vram_free_bytes,
    ) {
        report = report.with_vram_fit(vram_fit);
    }
    if measured_compute.is_none() {
        report = report.with_warning(
            "compute buffer estimated (150 MiB + 0.05 MiB/token); run `attune bench --model <file> --device gpu` to measure it",
        );
    }
    if measured_tflops.is_none() {
        report = report.with_warning(
            "GPU prefill uses the 15 TFLOP/s estimate; run `attune bench --model <file> --device gpu` to measure pp",
        );
    }
    if let Some(note) = moe_note(ctx.params, ctx.active_params) {
        report = report.with_warning(note);
    }
    Ok(report)
}

/// Sort configs fastest-first; ties keep the order the user typed.
fn sort_by_decode(reports: &mut [EstimateReport]) {
    reports.sort_by(|a, b| {
        b.decode_tps
            .partial_cmp(&a.decode_tps)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

/// Render the JSON contract: a bare report for one config, or the
/// `{ schema, model, configs: [...] }` document for several.
fn render_json(model: &str, reports: &[EstimateReport]) -> Result<String> {
    match reports {
        [single] => Ok(serde_json::to_string_pretty(single)?),
        _ => Ok(serde_json::to_string_pretty(&MultiEstimateReport::new(
            model,
            reports.to_vec(),
        ))?),
    }
}

/// `point [lo, hi]`, or `point [-]` when no interval is available.
fn format_interval(value: f64, lo: Option<f64>, hi: Option<f64>) -> String {
    match (lo, hi) {
        (Some(lo), Some(hi)) => format!("{value:.1} [{lo:.1}, {hi:.1}]"),
        _ => format!("{value:.1} [-]"),
    }
}

/// Human-readable peak line. A non-zero clock means the HAL derived the
/// GFLOPS from the detected max clock; 0.0 means the user passed `--gflops`.
/// A fallback peak is labelled as a baseline so it is never mistaken for a
/// measured max clock.
fn format_peak(gflops: f64, clock_ghz: f64, clock_fallback: bool) -> String {
    if clock_fallback {
        format!("{gflops:.1} GFLOPS @ {clock_ghz:.2} GHz baseline (clock unknown)")
    } else if clock_ghz.is_finite() && clock_ghz > 0.0 {
        format!("{gflops:.1} GFLOPS @ {clock_ghz:.2} GHz max")
    } else {
        format!("{gflops:.1} GFLOPS (explicit --gflops)")
    }
}

/// Compact parameter label for the probe line (`135M`, `8.03B`, …).
fn format_params(params: u64) -> String {
    if params >= 1_000_000_000 {
        format!("{:.2}B", params as f64 / 1_000_000_000.0)
    } else if params >= 1_000_000 {
        format!("{:.0}M", params as f64 / 1_000_000.0)
    } else {
        params.to_string()
    }
}

/// Human-readable summary of a probed GGUF header.
///
/// Shows the facts the file won with; `(catalog)` marks a parameter count that
/// came from the catalog because the file did not store
/// `general.parameter_count`.
fn print_probe(probe: &GgufProbe, params: u64) {
    let facts = &probe.facts;
    let source = if facts.param_estimate == 0 {
        " (catalog)"
    } else {
        ""
    };
    println!(
        "Probed:      {} | {} blocks | {} KV heads | {} params{}",
        facts.architecture,
        facts.block_count,
        facts.n_kv_heads,
        format_params(params),
        source,
    );
}

/// Human-readable fit status for the model line, reusing [`RamFit`] only (no
/// new sizing math).
fn format_fit(fit: RamFit) -> String {
    if fit.fits {
        format!(
            "OK ({:.1}/{:.1} GB)",
            fit.peak_bytes / 1e9,
            fit.avail_bytes / 1e9
        )
    } else {
        let warning = fit.warning().unwrap_or_else(|| "OOM".to_string());
        let detail = warning.strip_prefix("OOM: ").unwrap_or(&warning);
        format!("OOM ({detail})")
    }
}

/// The `Model: <source> (<params>) | Fit: …` prefix shared by both outputs.
fn format_model_line(display: &str, params: u64, fit: Option<RamFit>) -> String {
    let mut line = format!("{} ({})", display, format_params(params));
    if let Some(fit) = fit {
        line.push_str(" | Fit: ");
        line.push_str(&format_fit(fit));
    }
    line
}

/// Largest footprint across configs, so a multi-quant model line never claims
/// a fit that one of the requested formats would break.
fn worst_fit(reports: &[EstimateReport]) -> Option<RamFit> {
    reports
        .iter()
        .filter_map(|report| report.ram_fit)
        .max_by(|a, b| {
            a.peak_bytes
                .partial_cmp(&b.peak_bytes)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
}

/// Human label for the device a report was built for, with the GPU plan when
/// present: `gpu (RTX 4050, 37/37 layers, 15.0 TFLOP/s prefill estimated)`.
fn format_device(report: &EstimateReport) -> String {
    let device = report
        .inputs
        .as_ref()
        .and_then(|inputs| inputs.device.as_deref())
        .unwrap_or("cpu");
    match report.gpu.as_ref() {
        Some(gpu) => format!(
            "{device} ({}, {}/{} layers, {:.1} TFLOP/s prefill {})",
            gpu.name,
            gpu.gpu_layers,
            gpu.offloadable_layers,
            gpu.prefill_tflops,
            if gpu.prefill_measured {
                "measured"
            } else {
                "estimated"
            },
        ),
        None => device.to_string(),
    }
}

/// Human VRAM line: `free − needed = margin`, plus the compute-buffer source.
fn format_vram_fit(fit: &VramFit) -> String {
    format!(
        "{:.2} GB needed (weights {:.2} + KV {:.2} + compute {:.2} {}), {:.2} GB free ({:+.2} GB margin)",
        fit.needed_bytes / 1e9,
        fit.weight_bytes / 1e9,
        fit.kv_bytes / 1e9,
        fit.compute_buffer_bytes / 1e9,
        fit.compute_buffer_source.as_str(),
        fit.free_bytes / 1e9,
        fit.margin_bytes / 1e9,
    )
}

/// Peak line for a report. A GPU report's `gflops` is the prefill ceiling,
/// not the CPU FP32 peak, so it is labelled as GPU prefill instead.
fn format_peak_line(report: &EstimateReport, clock_fallback: bool) -> String {
    let flops_gflops = report.inputs.as_ref().map_or(0.0, |inputs| inputs.gflops);
    if let Some(gpu) = report.gpu.as_ref() {
        return format!(
            "{flops_gflops:.1} GFLOPS (GPU prefill {}, {}/{} layers)",
            if gpu.prefill_measured {
                "measured"
            } else {
                "estimated 15 TFLOP/s"
            },
            gpu.gpu_layers,
            gpu.offloadable_layers,
        );
    }
    let clock_ghz = report
        .inputs
        .as_ref()
        .map_or(0.0, |inputs| inputs.clock_ghz);
    format_peak(flops_gflops, clock_ghz, clock_fallback)
}

/// Existing single-config human output. Interval lines are only added when a
/// measured spread produced bounds, so the no-spread output is unchanged.
/// Warnings print last so a degraded input is impossible to miss.
#[allow(clippy::too_many_arguments)]
fn print_single(
    report: &EstimateReport,
    prompt_tokens: u64,
    clock_fallback: bool,
    display: &str,
    params: u64,
    weight_bytes: Option<u64>,
    ctx_note: Option<&str>,
    ram_pinned: bool,
) {
    let bw_gbps = report.inputs.as_ref().map_or(0.0, |inputs| inputs.bw_gbps);
    let flops_gflops = report.inputs.as_ref().map_or(0.0, |inputs| inputs.gflops);
    let ai_star = report.ridge_ai.unwrap_or(0.0);
    let margin_pct = report.margin_pct.unwrap_or(0.0);
    let workload_ai =
        decode_ai(weight_bytes_for(params, report.quant, weight_bytes) / params as f64)
            .unwrap_or(0.0);
    let prefill_ms_ttft = report.prefill_ms_ttft.unwrap_or(0.0);

    println!(
        "Model:       {}",
        format_model_line(display, params, report.ram_fit)
    );
    if let Some(note) = ctx_note {
        println!("Ctx:         {note}");
    }
    println!("Device:      {}", format_device(report));
    println!("Engine:      {}", super::engine_label());
    println!(
        "Decode:      {:.1} tok/s ({} {})",
        report.decode_tps, report.model, report.quant,
    );
    if let Some(calibration) = report.calibration.as_ref() {
        println!(
            "Calibrated:  {:.1} tok/s (eta={:.3}, calibrated; measured {:.1} tok/s)",
            calibration.calibrated_decode_tps,
            calibration.inputs.eta_mem,
            calibration.measured_decode_tps,
        );
    }
    if let (Some(lo), Some(hi)) = (report.decode_tps_lo, report.decode_tps_hi) {
        let level = report
            .confidence
            .as_ref()
            .map_or("unknown", |confidence| confidence.level.as_str());
        println!("Decode range: {lo:.1} - {hi:.1} tok/s ({level} confidence)");
    }
    println!("TTFT:        {prefill_ms_ttft:.1} ms (prefill {prompt_tokens} tok)");
    if let Some(calibration) = report.calibration.as_ref() {
        if let (Some(measured), Some(calibrated)) = (
            calibration.measured_ttft_ms,
            calibration.calibrated_prefill_ms_ttft,
        ) {
            println!(
                "Calibrated TTFT: {:.1} ms (eta={:.3}, calibrated; measured {:.1} ms)",
                calibrated, calibration.inputs.eta_comp, measured,
            );
        }
    }
    if let (Some(lo), Some(hi)) = (report.prefill_ms_lo, report.prefill_ms_hi) {
        println!("TTFT range:  {lo:.1} - {hi:.1} ms");
    }
    println!(
        "Bottleneck:  {} (decode AI {:.2} vs ridge {:.2} FLOP/byte, {:.1}% off)",
        report.bottleneck, workload_ai, ai_star, margin_pct,
    );
    println!("Peak:        {}", format_peak_line(report, clock_fallback));
    if let Some(gops) = report.inputs.as_ref().and_then(|inputs| inputs.int8_gops) {
        println!("Int8 peak:   {gops:.1} GOPS (measured; quantized prefill ceiling)");
    }
    println!(
        "Ridge:       {:.2} FLOP/byte ({:.1} GFLOPS / {:.1} GB/s)",
        ai_star, flops_gflops, bw_gbps,
    );
    if let Some(fit) = report.ram_fit {
        println!(
            "RAM:         {:.1} GB needed (weights {:.1} + KV {:.1}), {:.1} GB available {} ({})",
            fit.peak_bytes / 1e9,
            fit.weight_bytes / 1e9,
            fit.kv_bytes / 1e9,
            fit.avail_bytes / 1e9,
            if ram_pinned {
                "(pinned budget)"
            } else {
                super::free_now_label()
            },
            if fit.fits { "fits" } else { "OOM" },
        );
    }
    if let Some(fit) = report.vram_fit.as_ref() {
        println!("VRAM:        {}", format_vram_fit(fit));
    }
    print_warnings(report);
}

/// Print the report's non-fatal notices, if any — report-level first, then
/// the calibration block's (same strings as the JSON `warnings` fields).
fn print_warnings(report: &EstimateReport) {
    for warning in &report.warnings {
        println!("Warning:     {warning}");
    }
    if let Some(calibration) = report.calibration.as_ref() {
        for warning in &calibration.warnings {
            println!("Warning:     {warning}");
        }
    }
}

/// Multi-config human output, already sorted fastest-first by the caller.
fn print_table(
    reports: &[EstimateReport],
    prompt_tokens: u64,
    clock_fallback: bool,
    display: &str,
    params: u64,
    ctx_note: Option<&str>,
) {
    println!(
        "Model:  {}",
        format_model_line(display, params, worst_fit(reports))
    );
    if let Some(note) = ctx_note {
        println!("Ctx:    {note}");
    }
    if let Some(first) = reports.first() {
        println!("Device: {}", format_device(first));
    }
    println!("Engine: {}", super::engine_label());
    println!("Prompt: {prompt_tokens} tok");
    if let Some(inputs) = reports.first().and_then(|report| report.inputs.as_ref()) {
        let peak = reports
            .first()
            .map(|report| format_peak_line(report, clock_fallback))
            .unwrap_or_default();
        println!("Inputs: {:.1} GB/s, {}", inputs.bw_gbps, peak);
        if let Some(gops) = inputs.int8_gops {
            println!("Int8:   {gops:.1} GOPS (quantized prefill ceiling)");
        }
    }
    println!();
    println!(
        "{:<8} {:<26} {:<26} {:<17} Confidence",
        "Quant", "Decode tok/s [lo, hi]", "TTFT ms [lo, hi]", "Bottleneck"
    );
    for report in reports {
        let decode = format_interval(
            report.decode_tps,
            report.decode_tps_lo,
            report.decode_tps_hi,
        );
        let prefill = report.prefill_ms_ttft.map_or_else(
            || "-".to_string(),
            |value| format_interval(value, report.prefill_ms_lo, report.prefill_ms_hi),
        );
        let level = report
            .confidence
            .as_ref()
            .map_or("unavailable", |confidence| confidence.level.as_str());
        // `Quant`/`Bottleneck` have custom `Display` impls that bypass
        // formatter padding, so pad their string forms explicitly.
        println!(
            "{:<8} {:<26} {:<26} {:<17} {}",
            report.quant.as_str(),
            decode,
            prefill,
            report.bottleneck.to_string(),
            level,
        );
    }

    if let Some(confidence) = reports
        .first()
        .and_then(|report| report.confidence.as_ref())
    {
        println!("\nConfidence: {} ({})", confidence.level, confidence.method);
    }
    // GPU configs carry their own VRAM footprint; print the per-quant margin
    // once per config so edge cases are visible instead of a bare fit flag.
    for report in reports {
        if let Some(fit) = report.vram_fit.as_ref() {
            println!("VRAM {}: {}", report.quant.as_str(), format_vram_fit(fit));
        }
    }
    // Warnings are input-level (identical across configs), so the first
    // report represents all of them.
    if let Some(first) = reports.first() {
        for warning in &first.warnings {
            println!("Warning:     {warning}");
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    model: Option<&str>,
    params: Option<&str>,
    quant: &str,
    bandwidth_gbps: Option<f64>,
    spread_pct: Option<f64>,
    gflops: Option<f64>,
    arch: Option<&str>,
    arch_overrides: super::model::ArchOverrides,
    max_ram: Option<&str>,
    prompt_tokens: u64,
    gen_tokens: u64,
    ctx: Option<u32>,
    bench_json: Option<&Path>,
    bench_quant: Option<&str>,
    calibrate: bool,
    refresh_catalog: bool,
    device: TuneDevice,
    json: bool,
) -> Result<()> {
    let ModelResolution {
        label,
        display,
        params: params_count,
        active_params,
        arch,
        kv_per_token,
        ctx_default: ctx_max,
        provenance,
        gguf,
        weight_bytes,
        warnings: model_warnings,
        ..
    } = resolve_model(model, params, arch, arch_overrides, refresh_catalog, None)?;
    // One resolver result feeds every config below, so multi-quant tables and
    // single reports cannot disagree on params, KV shape, context or warnings.
    // `provenance` is carried for tests/future reporting; it does not change
    // the math.
    let _ = provenance;
    // Explicit --ctx wins; otherwise the documented maximum capped at 4096.
    let ctx_explicit = ctx.is_some();
    let resolved_ctx = resolve_ctx(ctx, ctx_max);
    let ctx_note = (!ctx_explicit).then(|| format_ctx_default(resolved_ctx, ctx_max));
    let quants = parse_quants(quant)?;
    // The bench's own quant is only known when the user states it; without
    // the flag no quant-mismatch warning can be produced (and none is).
    let bench_quant = bench_quant
        .map(str::parse::<Quant>)
        .transpose()
        .map_err(|e: EstimateError| anyhow!("{e}"))?;

    // Resolve the compute peak before the ~1 s bandwidth probe so a missing
    // theoretical peak fails fast. A GPU-only prediction does not use the CPU
    // peak at all (its split roofline needs RAM bandwidth, measured below),
    // so an unusable CPU peak must not block it.
    let compute = if device == TuneDevice::Gpu {
        ComputeResolution {
            gflops: 0.0,
            clock_ghz: 0.0,
            clock_fallback: false,
        }
    } else {
        resolve_compute(gflops)?
    };

    // A supplied bench report is also the confidence-spread source, so load it
    // before resolving bandwidth.
    let bench = match bench_json {
        Some(path) => Some(load_bench_report(path)?),
        None => None,
    };
    let bandwidth = resolve_bandwidth(bandwidth_gbps, spread_pct, bench.as_ref())?;

    // Measured after the bandwidth probe, never alongside it.
    let int8_gops = if device == TuneDevice::Gpu
        || gflops.is_some()
        || quants.iter().all(|q| *q == Quant::Fp16)
    {
        None
    } else {
        measured_int8_gops(bench.as_ref())
    };
    // GPU detection only when the user asked for it; `auto` may still fall
    // back to CPU with a note when no usable adapter exists.
    let (gpu_facts, gpu_note) = resolve_gpu_facts(device)?;
    let hw = HwInputs {
        bw_gbps: bandwidth.gbps,
        flops_gflops: compute.gflops,
        int8_gops,
    };
    // A `--max-ram` budget is a deliberate pin; otherwise probe fresh, which
    // is why the fit label says "(free now)".
    let ram_avail_bytes = match max_ram {
        Some(budget) => Some(super::recommend::parse_size(budget)?),
        None => detect_available_ram_bytes(),
    };
    let context = ReportContext {
        label: &label,
        params: params_count,
        active_params,
        prompt_tokens,
        gen_tokens,
        weight_bytes,
        ctx: resolved_ctx,
        n_layers: arch.as_ref().map(|arch| arch.n_layer),
        ctx_max,
        arch: arch.map(|arch| arch.name),
        kv_per_token,
        hw,
        clock_ghz: compute.clock_ghz,
        ram_avail_bytes,
        spread_pct: bandwidth.spread_pct,
        spread_method: &bandwidth.method,
    };

    let mut reports = Vec::with_capacity(quants.len());
    for quant in quants {
        let mut report = if device == TuneDevice::Gpu {
            let gpu = gpu_facts
                .as_ref()
                .ok_or_else(|| anyhow!("no GPU detected\n{GPU_FIX_HINT}"))?;
            build_gpu_report(&context, quant, gpu, bench.as_ref())
                .map_err(|err| anyhow!("GPU prediction failed: {err}\n{GPU_FIX_HINT}"))?
        } else {
            let cpu_report = build_report(&context, quant)?;
            match (&gpu_facts, device) {
                (Some(gpu), TuneDevice::Auto) => {
                    match build_gpu_report(&context, quant, gpu, bench.as_ref()) {
                        Ok(gpu_report) if gpu_report.decode_tps > cpu_report.decode_tps => {
                            gpu_report
                        }
                        Ok(gpu_report) => {
                            let cpu_tps = cpu_report.decode_tps;
                            let mut chosen = cpu_report;
                            chosen = chosen.with_warning(format!(
                                "auto: GPU predicted {:.1} tok/s < CPU {:.1} tok/s -> cpu",
                                gpu_report.decode_tps, cpu_tps
                            ));
                            chosen
                        }
                        Err(err) => {
                            let mut chosen = cpu_report;
                            chosen = chosen
                                .with_warning(format!("auto: GPU unavailable ({err}) -> cpu"));
                            chosen
                        }
                    }
                }
                _ => cpu_report,
            }
        };
        for warning in &model_warnings {
            report = report.with_warning(warning);
        }
        if let Some(note) = &gpu_note {
            report = report.with_warning(note);
        }
        let report_is_gpu = report
            .inputs
            .as_ref()
            .and_then(|inputs| inputs.device.as_deref())
            == Some("gpu");
        if compute.clock_fallback && !report_is_gpu {
            report = report.with_warning(CLOCK_FALLBACK_WARNING);
        }
        if calibrate {
            let bench = bench.as_ref().ok_or_else(|| {
                anyhow!("--calibrate requires --bench-json <PATH> with an e2e block")
            })?;
            let path = bench_json.ok_or_else(|| {
                anyhow!("--calibrate requires --bench-json <PATH> with an e2e block")
            })?;
            let calibration = calibrate_with_bench(
                bench,
                report.decode_tps,
                report.prefill_ms_ttft.unwrap_or(0.0),
                path,
                bench_quant,
                quant,
                prompt_tokens,
            )?;
            report = report.with_calibration(calibration);
        }
        reports.push(report);
    }

    sort_by_decode(&mut reports);

    if json {
        println!("{}", render_json(&label, &reports)?);
        return Ok(());
    }

    if let Some(probe) = gguf.as_ref() {
        print_probe(probe, params_count);
    }
    if let [report] = reports.as_slice() {
        print_single(
            report,
            prompt_tokens,
            compute.clock_fallback,
            &display,
            params_count,
            weight_bytes,
            ctx_note.as_deref(),
            max_ram.is_some(),
        );
    } else {
        print_table(
            &reports,
            prompt_tokens,
            compute.clock_fallback,
            &display,
            params_count,
            ctx_note.as_deref(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::model::{
        resolve_catalog_name, ArchOverrides, ModelProvenance, KV_EXCLUDED_WARNING,
    };
    use super::*;

    use attune_bench::bandwidth::{FullBandwidthResult, KernelStats, ReadResult};
    use attune_bench::e2e::E2eResult;
    use attune_estimate::model::registry::{parse_catalog, CatalogOrigin, LoadedCatalog, SNAPSHOT};
    use attune_estimate::{kv_bytes_per_token, parse_arch};

    const TYPE_STRING: u32 = 8;
    const TYPE_UINT32: u32 = 4;
    const TYPE_UINT64: u32 = 10;

    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u64(bytes: &mut Vec<u8>, value: u64) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        push_u64(bytes, value.len() as u64);
        bytes.extend_from_slice(value.as_bytes());
    }

    fn push_key(bytes: &mut Vec<u8>, key: &str, value_type: u32) {
        push_string(bytes, key);
        push_u32(bytes, value_type);
    }

    /// Build a fake GGUF header (no tensor payload) for the CLI tests.
    fn fake_gguf(
        architecture: &str,
        block_count: u32,
        embedding_length: u32,
        head_count: u32,
        kv_heads: Option<u32>,
        params: Option<u64>,
    ) -> Vec<u8> {
        let kv_count =
            4 + if kv_heads.is_some() { 1 } else { 0 } + if params.is_some() { 1 } else { 0 };
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 0); // tensor_count
        push_u64(&mut bytes, kv_count);

        push_key(&mut bytes, "general.architecture", TYPE_STRING);
        push_string(&mut bytes, architecture);
        push_key(
            &mut bytes,
            &format!("{architecture}.block_count"),
            TYPE_UINT32,
        );
        push_u32(&mut bytes, block_count);
        push_key(
            &mut bytes,
            &format!("{architecture}.embedding_length"),
            TYPE_UINT32,
        );
        push_u32(&mut bytes, embedding_length);
        push_key(
            &mut bytes,
            &format!("{architecture}.attention.head_count"),
            TYPE_UINT32,
        );
        push_u32(&mut bytes, head_count);
        if let Some(kv_heads) = kv_heads {
            push_key(
                &mut bytes,
                &format!("{architecture}.attention.head_count_kv"),
                TYPE_UINT32,
            );
            push_u32(&mut bytes, kv_heads);
        }
        if let Some(params) = params {
            push_key(&mut bytes, "general.parameter_count", TYPE_UINT64);
            push_u64(&mut bytes, params);
        }
        bytes
    }

    /// Append `<arch>.<suffix>` as a UINT32 key (MoE header fixture).
    fn push_arch_key(bytes: &mut Vec<u8>, arch: &str, suffix: &str, value: u32) {
        push_key(bytes, &format!("{arch}.{suffix}"), TYPE_UINT32);
        push_u32(bytes, value);
    }

    fn write_temp_gguf(tag: &str, name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("attune-cli-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join(name);
        std::fs::write(&path, bytes).expect("write fake GGUF");
        path
    }

    fn cleanup_temp_gguf(path: &Path) {
        if let Some(dir) = path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Canned bench report with an e2e block — no real JSON file is committed.
    fn bench_with_e2e(tok_s: f64, ttft_ms: f64) -> BenchReport {
        BenchReport {
            schema: attune_bench::SCHEMA.to_string(),
            mode: "full".to_string(),
            bandwidth: Some(attune_bench::BandwidthReport::Full(FullBandwidthResult {
                read: KernelStats {
                    median_gbps: 20.0,
                    best_gbps: 22.0,
                },
                write: KernelStats {
                    median_gbps: 14.0,
                    best_gbps: 16.0,
                },
                copy: KernelStats {
                    median_gbps: 18.0,
                    best_gbps: 20.0,
                },
                buffer_mib: 256,
                threads: 8,
                reps: 5,
                flops: None,
                resources: None,
            })),
            flops: None,
            int8: None,
            resources: None,
            e2e: Some(E2eResult {
                engine: "11804".to_string(),
                model: "/models/tiny.gguf".to_string(),
                prompt_tokens: 128,
                eval_tokens: 32,
                ttft_ms,
                tpot_ms: 1_000.0 / tok_s,
                tok_s,
                ram_peak_bytes: 1_073_741_824,
                cpu_avg_pct: 70.0,
                power_avg_watts: None,
                elapsed_ms: 0.0,
                compute_buffer_bytes: None,
            }),
            gpu: None,
        }
    }

    #[test]
    fn parses_a_bare_bench_report() {
        let report = bench_with_e2e(55.6, 120.0);
        let text = serde_json::to_string(&report).expect("serialize BenchReport");
        let parsed = parse_bench_report(&text).expect("parse bare report");
        assert_eq!(parsed, report);
    }

    #[test]
    fn parses_the_cli_envelope_written_by_save() {
        let report = bench_with_e2e(55.6, 120.0);
        let text = serde_json::json!({
            "llama": { "version": "11804", "model": "/models/tiny.gguf" },
            "bench": report,
        })
        .to_string();
        let parsed = parse_bench_report(&text).expect("parse envelope");
        assert_eq!(parsed.e2e.expect("e2e block").tok_s, 55.6);
    }

    #[test]
    fn calibration_fixture_matches_measured_by_construction() {
        let bench = bench_with_e2e(55.6, 120.0);
        let calibration = calibrate_with_bench(
            &bench,
            246.9,
            2764.8,
            Path::new("bench.json"),
            None,
            Quant::Q4_K_M,
            128,
        )
        .expect("calibration should succeed");
        // 55.6 / 246.9 = 0.22519…
        assert!(
            (calibration.inputs.eta_mem - 0.225).abs() < 0.001,
            "got {}",
            calibration.inputs.eta_mem
        );
        // calibrated = raw × eta = measured, so the error is zero by
        // construction (up to float noise).
        assert!(
            (calibration.calibrated_decode_tps - 55.6).abs() < 1e-9,
            "got {}",
            calibration.calibrated_decode_tps
        );
        // Prefill is inverted and clamped: 2764.8 / 120 is far above MAX_ETA.
        assert_eq!(calibration.inputs.eta_comp, attune_estimate::MAX_ETA);
        assert_eq!(calibration.measured_ttft_ms, Some(120.0));
        assert!(calibration.calibrated_prefill_ms_ttft.is_some());
        // The clamped prefill eta must warn (bench prompt 128 matches the
        // estimate prompt here, so clamping is the only warning).
        assert_eq!(
            calibration.warnings,
            vec!["eta clamped, unreliable".to_string()]
        );
    }

    #[test]
    fn matching_workload_calibrates_without_warnings() {
        // eta_mem = 55.6/246.9 ≈ 0.225 (unclamped); eta_comp neutral via
        // missing TTFT, so nothing is clamped and prompts match (128).
        let bench = bench_with_e2e(55.6, 0.0);
        let calibration = calibrate_with_bench(
            &bench,
            246.9,
            2764.8,
            Path::new("bench.json"),
            None,
            Quant::Q4_K_M,
            128,
        )
        .expect("calibration should succeed");
        assert!(
            calibration.warnings.is_empty(),
            "got {:?}",
            calibration.warnings
        );
    }

    #[test]
    fn quant_mismatch_warns_but_still_calibrates() {
        let bench = bench_with_e2e(55.6, 120.0);
        let calibration = calibrate_with_bench(
            &bench,
            246.9,
            2764.8,
            Path::new("bench.json"),
            Some(Quant::Q4_K_M),
            Quant::Fp16,
            128,
        )
        .expect("mismatch must warn, not fail");
        assert!(
            calibration
                .warnings
                .iter()
                .any(|w| w == "eta from q4_k_m applied to fp16"),
            "got {:?}",
            calibration.warnings
        );
        // Same quant on both sides: no quant warning (clamp warning may
        // still apply — here eta_comp is clamped, so exactly one remains).
        let same = calibrate_with_bench(
            &bench,
            246.9,
            2764.8,
            Path::new("bench.json"),
            Some(Quant::Q4_K_M),
            Quant::Q4_K_M,
            128,
        )
        .expect("same quant should succeed");
        assert!(
            !same.warnings.iter().any(|w| w.contains("applied to")),
            "got {:?}",
            same.warnings
        );
    }

    #[test]
    fn prompt_mismatch_warns_with_both_lengths() {
        let bench = bench_with_e2e(55.6, 120.0);
        let calibration = calibrate_with_bench(
            &bench,
            246.9,
            2764.8,
            Path::new("bench.json"),
            None,
            Quant::Q4_K_M,
            512,
        )
        .expect("mismatch must warn, not fail");
        assert!(
            calibration
                .warnings
                .iter()
                .any(|w| w == "prompt mismatch 128 vs 512"),
            "got {:?}",
            calibration.warnings
        );
    }

    #[test]
    fn missing_e2e_block_is_a_clean_error() {
        let mut bench = bench_with_e2e(55.6, 120.0);
        bench.e2e = None;
        let err = calibrate_with_bench(
            &bench,
            246.9,
            2764.8,
            Path::new("bench.json"),
            None,
            Quant::Q4_K_M,
            128,
        )
        .expect_err("missing e2e must be an error");
        assert!(
            matches!(err, EstimateError::CalibrationUnavailable(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn zero_decode_rate_is_a_clean_error() {
        let bench = bench_with_e2e(0.0, 120.0);
        let err = calibrate_with_bench(
            &bench,
            246.9,
            2764.8,
            Path::new("bench.json"),
            None,
            Quant::Q4_K_M,
            128,
        )
        .expect_err("zero tok/s must be an error");
        assert!(
            matches!(err, EstimateError::CalibrationUnavailable(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn missing_ttft_only_skips_prefill_calibration() {
        let bench = bench_with_e2e(55.6, 0.0);
        let calibration = calibrate_with_bench(
            &bench,
            246.9,
            2764.8,
            Path::new("bench.json"),
            None,
            Quant::Q4_K_M,
            128,
        )
        .expect("decode-only calibration should succeed");
        assert_eq!(calibration.inputs.eta_comp, 1.0);
        assert_eq!(calibration.measured_ttft_ms, None);
        assert_eq!(calibration.calibrated_prefill_ms_ttft, None);
    }

    fn fake_gpu(name: &str, free: Option<u64>) -> attune_hal::GpuDevice {
        attune_hal::GpuDevice {
            vendor: "nvidia".to_string(),
            name: name.to_string(),
            vram_total_bytes: free,
            vram_free_bytes: free,
            driver: None,
            source: "test".to_string(),
        }
    }

    #[test]
    fn gpu_choice_errors_for_gpu_and_notes_the_cpu_fallback_for_auto() {
        let devices = [fake_gpu(
            "NVIDIA GeForce RTX 4050 Laptop GPU",
            Some(6_000_000_000),
        )];
        let (facts, note) = choose_gpu_facts(TuneDevice::Auto, &devices).expect("auto");
        let facts = facts.expect("a usable GPU");
        assert_eq!(facts.name, "NVIDIA GeForce RTX 4050 Laptop GPU");
        assert!((facts.vram_gbps - 192.0 * GPU_DECODE_EFFICIENCY).abs() < 1e-9);
        assert!(note.is_none());

        let (facts, note) = choose_gpu_facts(TuneDevice::Auto, &[]).expect("auto falls back");
        assert!(facts.is_none());
        assert!(note.as_deref().unwrap_or("").contains("no usable GPU"));
        assert!(choose_gpu_facts(TuneDevice::Gpu, &[]).is_err());

        let unknown = [fake_gpu("Mystery GPU 9000", Some(8_000_000_000))];
        let (facts, note) = choose_gpu_facts(TuneDevice::Auto, &unknown).expect("auto");
        assert!(facts.is_none());
        assert!(note.as_deref().unwrap_or("").contains("bandwidth unknown"));
        let err = choose_gpu_facts(TuneDevice::Gpu, &unknown).expect_err("gpu must fail");
        assert!(err.to_string().contains("bandwidth unknown"), "{err}");
    }

    #[test]
    fn gpu_prediction_labels_the_device_and_carries_the_vram_margin() {
        let mut ctx = context(None, "unavailable");
        ctx.params = 4_022_468_096;
        ctx.prompt_tokens = 512;
        ctx.gen_tokens = 128;
        ctx.ctx = 4096;
        ctx.n_layers = Some(36);
        ctx.kv_per_token = 32_768.0;
        let gpu = GpuFacts {
            name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
            vram_free_bytes: 6_000_000_000,
            vram_gbps: 192.0 * GPU_DECODE_EFFICIENCY,
        };
        let report = build_gpu_report(&ctx, Quant::Q4_K_M, &gpu, None).expect("gpu report");
        assert!(report.decode_tps > 0.0);
        assert!(report.prefill_ms_ttft.unwrap_or(0.0) > 0.0);
        assert_eq!(
            report
                .inputs
                .as_ref()
                .and_then(|inputs| inputs.device.as_deref()),
            Some("gpu")
        );
        let fit = report.vram_fit.expect("vram fit");
        assert!((fit.margin_bytes - (fit.budget_bytes - fit.needed_bytes)).abs() < 1e-6);
        assert!(format_device(&report).starts_with("gpu (NVIDIA GeForce RTX 4050"));
        let json = serde_json::to_string(&report).expect("json");
        assert!(json.contains("\"device\":\"gpu\""), "{json}");
        assert!(json.contains("\"vram_fit\""), "{json}");
        assert!(json.contains("\"gpu\""), "{json}");
    }

    fn context(spread_pct: Option<f64>, spread_method: &'static str) -> ReportContext<'static> {
        ReportContext {
            label: "135M",
            params: 135_000_000,
            active_params: None,
            prompt_tokens: 512,
            gen_tokens: 128,
            weight_bytes: None,
            ctx: 2048,
            n_layers: None,
            ctx_max: None,
            arch: None,
            kv_per_token: 0.0,
            hw: HwInputs {
                bw_gbps: 20.0,
                flops_gflops: 50.0,
                int8_gops: None,
            },
            clock_ghz: 4.0,
            ram_avail_bytes: None,
            spread_pct,
            spread_method,
        }
    }

    #[test]
    fn moe_report_streams_the_active_share_and_keeps_the_full_footprint() {
        let mut ctx = context(None, "test");
        ctx.params = 30_532_122_624;
        ctx.active_params = Some(3_353_032_704);
        ctx.weight_bytes = Some(18_556_685_824);
        ctx.kv_per_token = 98_304.0;
        ctx.ctx = 4096;

        let report = build_report(&ctx, Quant::Q4_K_M).expect("MoE report");
        let decode_bytes = 18_556_685_824.0 * (3_353_032_704.0 / 30_532_122_624.0);
        let want = predict_decode_tps_from_bytes(
            decode_bytes,
            20.0,
            98_304.0,
            kv_filled_tokens(512, 128, 4096),
        )
        .expect("decode");
        assert!((report.decode_tps - want).abs() < 1e-9);
        // Reading the whole file would be ~9x slower.
        let dense = predict_decode_tps_from_bytes(
            18_556_685_824.0,
            20.0,
            98_304.0,
            kv_filled_tokens(512, 128, 4096),
        )
        .expect("dense decode");
        assert!(report.decode_tps > 8.0 * dense);

        // Prefill computes only the active experts too.
        let want_ttft = ctx
            .hw
            .predict_prefill_ms(3_353_032_704, 512, Quant::Q4_K_M)
            .expect("prefill");
        assert!((report.prefill_ms_ttft.expect("ttft") - want_ttft).abs() < 1e-9);
        assert!(
            report.warnings.iter().any(|w| w.starts_with("MoE:")),
            "{:?}",
            report.warnings
        );
    }

    #[test]
    fn format_peak_names_the_clock_or_the_override() {
        assert_eq!(
            format_peak(1024.0, 4.0, false),
            "1024.0 GFLOPS @ 4.00 GHz max"
        );
        assert_eq!(
            format_peak(50.0, 0.0, false),
            "50.0 GFLOPS (explicit --gflops)"
        );
        assert_eq!(
            format_peak(50.0, f64::NAN, false),
            "50.0 GFLOPS (explicit --gflops)"
        );
        assert_eq!(
            format_peak(256.0, 1.0, true),
            "256.0 GFLOPS @ 1.00 GHz baseline (clock unknown)"
        );
    }

    #[test]
    fn baseline_peak_matches_the_1ghz_convention() {
        let avx2 = vec!["AVX2".to_string()];
        assert_eq!(baseline_peak(8, &avx2), Some(256.0));
        // No FMA path: even the baseline yields nothing, so the caller keeps
        // the loud --gflops error.
        assert_eq!(baseline_peak(8, &[]), None);
        assert_eq!(baseline_peak(0, &avx2), None);
    }

    #[test]
    fn resolve_ctx_caps_the_default_at_4096_but_keeps_explicit_and_smaller_maxima() {
        // Explicit --ctx always wins, even above the cap.
        assert_eq!(resolve_ctx(Some(2_048), Some(262_144)), 2_048);
        assert_eq!(resolve_ctx(Some(8_192), Some(2_048)), 8_192);
        // No explicit value: min(4096, documented maximum).
        assert_eq!(resolve_ctx(None, Some(262_144)), 4_096);
        assert_eq!(resolve_ctx(None, Some(2_048)), 2_048);
        assert_eq!(resolve_ctx(None, Some(4_096)), 4_096);
        // No documented maximum (GGUF without context_length, or manual).
        assert_eq!(resolve_ctx(None, None), DEFAULT_CTX);
        assert_eq!(DEFAULT_CTX, 4_096);
    }

    #[test]
    fn format_ctx_default_names_the_model_maximum() {
        assert_eq!(
            format_ctx_default(4_096, Some(262_144)),
            "4096 (default; model max 262144, pass --ctx to change)"
        );
        assert_eq!(
            format_ctx_default(2_048, Some(2_048)),
            "2048 (default; model max 2048, pass --ctx to change)"
        );
        assert_eq!(
            format_ctx_default(4_096, None),
            "4096 (default; model max unknown, pass --ctx to change)"
        );
    }

    fn snapshot_catalog() -> LoadedCatalog {
        LoadedCatalog {
            catalog: parse_catalog(SNAPSHOT).expect("snapshot parses"),
            origin: CatalogOrigin::Snapshot,
            date: String::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn resolve_model_resolves_a_live_catalog_id() {
        let loaded = snapshot_catalog();
        let resolved = resolve_catalog_name(
            &loaded,
            "qwen3-4b-instruct-2507",
            ArchOverrides::default(),
            None,
        )
        .expect("catalog model");
        assert_eq!(resolved.label, "qwen3-4b-instruct-2507");
        assert_eq!(resolved.params, 4_022_468_096);
        assert_eq!(resolved.arch.map(|arch| arch.name), Some("catalog"));
        assert_eq!(resolved.ctx_default, Some(262_144));
        // The default context caps the documented maximum at 4096.
        assert_eq!(resolve_ctx(None, resolved.ctx_default), 4_096);
        assert_eq!(resolved.provenance, ModelProvenance::Catalog);
        assert_eq!(resolved.warnings, Vec::<String>::new());
    }

    #[test]
    fn resolve_model_keeps_the_old_registry_names_working() {
        let loaded = snapshot_catalog();
        // `llama-3.1-8b` is not in the live catalog: the built-in registry is
        // the fallback so existing scripts and README examples keep working.
        assert!(loaded.catalog.find("llama-3.1-8b").is_err());

        let resolved =
            resolve_catalog_name(&loaded, "Llama-3.1-8B", ArchOverrides::default(), None)
                .expect("built-in catalog model");
        assert_eq!(resolved.label, "llama-3.1-8b");
        assert_eq!(resolved.display, "meta/llama-3.1-8b");
        assert_eq!(resolved.params, 8_030_000_000);
        assert_eq!(resolved.arch.map(|arch| arch.name), Some("llama-3.1-8b"));
        assert_eq!(resolved.kv_per_token, 131_072.0);
        assert_eq!(resolved.ctx_default, Some(131_072));
        assert_eq!(resolved.provenance, ModelProvenance::Catalog);
    }

    #[test]
    fn resolve_model_falls_back_to_params_and_arch() {
        let resolved = resolve_model(
            None,
            Some("8.03B"),
            Some("llama-3.1-8b"),
            ArchOverrides::default(),
            false,
            None,
        )
        .expect("explicit flags");
        assert_eq!(resolved.label, "8.03B");
        assert_eq!(resolved.params, 8_030_000_000);
        assert_eq!(resolved.arch.map(|arch| arch.name), Some("llama-3.1-8b"));
        assert_eq!(resolved.kv_per_token, 131_072.0);
        assert_eq!(resolved.ctx_default, None);
        assert_eq!(resolved.provenance, ModelProvenance::Manual);
        assert!(resolved.warnings.is_empty());

        let weights_only = resolve_model(
            None,
            Some("135M"),
            None,
            ArchOverrides::default(),
            false,
            None,
        )
        .expect("no arch");
        assert_eq!(weights_only.params, 135_000_000);
        assert_eq!(weights_only.arch, None);
        assert_eq!(weights_only.kv_per_token, 0.0);
        assert_eq!(weights_only.warnings, vec![KV_EXCLUDED_WARNING.to_string()]);
        assert_eq!(weights_only.provenance, ModelProvenance::Manual);
    }

    #[test]
    fn resolve_model_paths_resolve_to_the_same_inputs() {
        let loaded = snapshot_catalog();
        let via_model =
            resolve_catalog_name(&loaded, "Llama-3.1-8B", ArchOverrides::default(), None)
                .expect("built-in catalog");
        let via_flags = resolve_model(
            None,
            Some("8.03B"),
            Some("llama-3.1-8b"),
            ArchOverrides::default(),
            false,
            None,
        )
        .expect("explicit flags");
        assert_eq!(via_model.params, via_flags.params);
        assert_eq!(via_model.arch, via_flags.arch);
        assert_eq!(via_model.kv_per_token, via_flags.kv_per_token);
    }

    #[test]
    fn resolve_model_unknown_name_lists_close_live_ids_and_escapes() {
        let loaded = snapshot_catalog();
        let err = resolve_catalog_name(&loaded, "4b-instruct", ArchOverrides::default(), None)
            .expect_err("unknown name must fail");
        let message = err.to_string();
        assert!(message.contains("4b-instruct"), "message: {message}");
        assert!(
            message.contains("qwen3-4b-instruct-2507"),
            "message: {message}"
        );
        assert!(message.contains("`org/model`"), "message: {message}");
        assert!(message.contains("--params"), "message: {message}");
    }

    #[test]
    fn resolve_model_reads_the_expert_keys_of_a_moe_file() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 0); // tensor_count
        push_u64(&mut bytes, 10); // kv_count
        push_key(&mut bytes, "general.architecture", TYPE_STRING);
        push_string(&mut bytes, "qwen3moe");
        for (suffix, value) in [
            ("block_count", 48),
            ("embedding_length", 2048),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 4),
            ("attention.key_length", 128),
            ("expert_count", 128),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 768),
        ] {
            push_arch_key(&mut bytes, "qwen3moe", suffix, value);
        }
        push_key(&mut bytes, "general.parameter_count", TYPE_UINT64);
        push_u64(&mut bytes, 30_532_122_624);

        let path = write_temp_gguf("moe-file", "qwen3-30b-a3b-q4km.gguf", &bytes);
        let name = path.to_str().expect("temp path is UTF-8");
        let resolved = resolve_model(
            Some(name),
            None,
            None,
            ArchOverrides::default(),
            false,
            None,
        )
        .expect("MoE GGUF file");

        assert_eq!(resolved.params, 30_532_122_624);
        assert_eq!(resolved.active_params, Some(3_353_032_704));
        assert_eq!(resolved.compute_params(), 3_353_032_704);
        // Attention stays dense: 2 × 48 × 4 × 128 × 2 B per token.
        assert_eq!(resolved.kv_per_token, 98_304.0);
        assert_eq!(resolved.provenance, ModelProvenance::Gguf);
        cleanup_temp_gguf(&path);
    }

    #[test]
    fn resolve_model_probes_a_gguf_file_without_params() {
        let bytes = fake_gguf("llama", 36, 4096, 32, Some(8), Some(8_200_000_000));
        let path = write_temp_gguf("probe", "local-model.gguf", &bytes);
        let name = path.to_str().expect("temp path is UTF-8");

        let resolved = resolve_model(
            Some(name),
            None,
            None,
            ArchOverrides::default(),
            false,
            None,
        )
        .expect("GGUF file should resolve");
        assert_eq!(resolved.label, name);
        assert_eq!(resolved.display, attune_profile::display_path(&path));
        assert_eq!(resolved.params, 8_200_000_000);
        // 2 (K+V) × 36 layers × 8 KV heads × (4096/32) × 2 bytes.
        assert_eq!(resolved.kv_per_token, 2.0 * 36.0 * 8.0 * 128.0 * 2.0);
        assert_eq!(resolved.arch.map(|arch| arch.name), Some("gguf"));
        // No `context_length` key in this header: falls back to DEFAULT_CTX.
        assert_eq!(resolved.ctx_default, None);
        assert_eq!(resolve_ctx(None, resolved.ctx_default), DEFAULT_CTX);
        // Weights come from the file size, not the nominal bytes-per-param.
        assert_eq!(resolved.weight_bytes, Some(bytes.len() as u64));
        assert_eq!(resolved.provenance, ModelProvenance::Gguf);
        assert!(resolved.warnings.is_empty());

        let probe = resolved.gguf.as_ref().expect("probe result");
        assert_eq!(probe.facts.architecture, "llama");
        assert_eq!(probe.facts.block_count, 36);
        assert_eq!(probe.facts.n_kv_heads, 8);
        assert_eq!(probe.warning, None);
        cleanup_temp_gguf(&path);
    }

    #[test]
    fn explicit_geometry_fills_a_gguf_header_without_attention_keys() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 0); // tensor_count
        push_u64(&mut bytes, 3); // kv_count
        push_key(&mut bytes, "general.architecture", TYPE_STRING);
        push_string(&mut bytes, "llama");
        push_arch_key(&mut bytes, "llama", "block_count", 12);
        push_key(&mut bytes, "general.parameter_count", TYPE_UINT64);
        push_u64(&mut bytes, 1_000_000_000);
        let path = write_temp_gguf("manual-kv", "bare.gguf", &bytes);
        let name = path.to_str().expect("temp path is UTF-8");

        let resolved = resolve_model(
            Some(name),
            None,
            None,
            ArchOverrides {
                n_layer: Some(12),
                n_kv_heads: Some(4),
                head_dim: Some(64),
            },
            false,
            None,
        )
        .expect("overrides fill the missing shape");
        let arch = resolved.arch.expect("manual arch");
        assert_eq!((arch.n_layer, arch.n_kv_heads, arch.head_dim), (12, 4, 64));
        assert_eq!(resolved.kv_per_token, 2.0 * 12.0 * 4.0 * 64.0 * 2.0);
        assert!(!resolved
            .warnings
            .iter()
            .any(|warning| warning == KV_EXCLUDED_WARNING));
        cleanup_temp_gguf(&path);
    }

    #[test]
    fn resolve_model_gguf_context_length_is_the_ctx_default() {
        let mut bytes = fake_gguf("llama", 36, 4096, 32, Some(8), Some(8_200_000_000));
        // Bump kv_count (header offset 16) and append `llama.context_length`.
        bytes[16] += 1;
        push_key(&mut bytes, "llama.context_length", TYPE_UINT32);
        push_u32(&mut bytes, 8_192);
        let path = write_temp_gguf("ctxlen", "local-model.gguf", &bytes);
        let name = path.to_str().expect("temp path is UTF-8");

        let resolved = resolve_model(
            Some(name),
            None,
            None,
            ArchOverrides::default(),
            false,
            None,
        )
        .expect("GGUF resolves");
        // The header maximum is kept for the report, but the default ctx caps
        // it at 4096; an explicit --ctx always wins.
        assert_eq!(resolved.ctx_default, Some(8_192));
        assert_eq!(resolve_ctx(None, resolved.ctx_default), 4_096);
        assert_eq!(resolve_ctx(Some(512), resolved.ctx_default), 512);
        cleanup_temp_gguf(&path);
    }

    #[test]
    fn resolve_model_file_mismatch_warns_and_file_wins() {
        // No `general.parameter_count`: the catalog supplies 8.03B, while the
        // file says 36 layers against the catalog's 32.
        let bytes = fake_gguf("llama", 36, 4096, 32, Some(8), None);
        let path = write_temp_gguf("mismatch", "llama-3.1-8b.gguf", &bytes);
        let name = path.to_str().expect("temp path is UTF-8");

        let resolved = resolve_model(
            Some(name),
            None,
            None,
            ArchOverrides::default(),
            false,
            None,
        )
        .expect("GGUF file should resolve");
        assert_eq!(resolved.params, 8_030_000_000);
        assert_eq!(
            resolved
                .gguf
                .as_ref()
                .and_then(|probe| probe.warning.as_deref()),
            Some("catalog says 32 layers, file has 36")
        );
        // The file's 36 layers drive the KV size, not the catalog's 32.
        assert_eq!(resolved.kv_per_token, 2.0 * 36.0 * 8.0 * 128.0 * 2.0);
        assert_eq!(
            resolved.warnings,
            vec!["catalog says 32 layers, file has 36".to_string()]
        );
        cleanup_temp_gguf(&path);
    }

    #[test]
    fn resolve_model_corrupt_gguf_is_a_clean_error() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"NOPE");
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 0);
        push_u64(&mut bytes, 0);
        let path = write_temp_gguf("corrupt", "bad.gguf", &bytes);
        let name = path.to_str().expect("temp path is UTF-8");

        let err = resolve_model(
            Some(name),
            None,
            None,
            ArchOverrides::default(),
            false,
            None,
        )
        .expect_err("corrupt header must fail");
        let message = err.to_string();
        assert!(message.contains("failed to probe"), "message: {message}");
        assert!(message.contains("magic"), "message: {message}");
        cleanup_temp_gguf(&path);
    }

    #[test]
    fn build_report_includes_kv_and_lowers_raw_decode() {
        let mut ctx = context(None, "unavailable: test");
        ctx.kv_per_token = 38_400.0;

        let report = build_report(&ctx, Quant::Q4_K_M).expect("report");
        let bytes_per_param = Quant::Q4_K_M.bytes_per_param();
        let weights_only = ctx
            .hw
            .predict_decode_tps(ctx.params, bytes_per_param)
            .expect("weights-only prediction");
        let expected = ctx
            .hw
            .predict_decode_tps_with_kv(
                ctx.params,
                bytes_per_param,
                ctx.kv_per_token,
                kv_filled_tokens(ctx.prompt_tokens, ctx.gen_tokens, ctx.ctx),
            )
            .expect("kv prediction");

        assert_eq!(report.decode_tps, expected);
        assert!(
            report.decode_tps < weights_only,
            "KV must lower decode: {} vs {}",
            report.decode_tps,
            weights_only
        );
    }

    #[test]
    fn build_report_ctx_changes_ram_fit_but_not_decode() {
        let mut short = context(None, "unavailable: test");
        short.arch = Some("llama-3.1-8b");
        short.kv_per_token = kv_bytes_per_token(parse_arch("llama-3.1-8b").expect("preset"));
        short.ram_avail_bytes = Some(64e9);

        let mut long = context(None, "unavailable: test");
        long.arch = short.arch;
        long.kv_per_token = short.kv_per_token;
        long.ram_avail_bytes = short.ram_avail_bytes;
        long.ctx = 8_192;

        let short_report = build_report(&short, Quant::Q4_K_M).expect("short ctx report");
        let long_report = build_report(&long, Quant::Q4_K_M).expect("long ctx report");

        // KV capacity (RAM fit) scales with ctx.
        let short_fit = short_report.ram_fit.expect("short ram fit");
        let long_fit = long_report.ram_fit.expect("long ram fit");
        assert_eq!(short_fit.kv_bytes, short.kv_per_token * 2_048.0);
        assert_eq!(long_fit.kv_bytes, short.kv_per_token * 8_192.0);
        assert!(
            long_fit.kv_bytes > short_fit.kv_bytes,
            "ctx 8192 must need more KV than 2048"
        );
        // Decode reads the filled KV (512 + 128 / 2 = 576 tokens), not the
        // window, so ctx does not change it.
        assert!(
            (long_report.decode_tps - short_report.decode_tps).abs() < 1e-9,
            "ctx must not change decode: {} vs {}",
            long_report.decode_tps,
            short_report.decode_tps
        );
        let weights = Quant::Q4_K_M.bytes_per_param() * 135_000_000.0;
        let expected = 20e9 / (weights + 576.0 * short.kv_per_token);
        assert!((short_report.decode_tps - expected).abs() < 1e-6 * expected);

        // `inputs` echoes the resolved arch/ctx used, not the raw flags.
        let inputs = short_report.inputs.expect("inputs");
        assert_eq!(inputs.arch.as_deref(), Some("llama-3.1-8b"));
        assert_eq!(inputs.ctx, Some(2_048));
    }

    #[test]
    fn build_report_uses_gguf_file_bytes_for_decode_and_ram_fit() {
        let mut ctx = context(None, "unavailable: test");
        ctx.weight_bytes = Some(103_700_000);
        ctx.ram_avail_bytes = Some(16e9);

        let report = build_report(&ctx, Quant::Q4_K_M).expect("report");
        let expected = 20e9 / 103_700_000.0;
        assert!((report.decode_tps - expected).abs() < 1e-6 * expected);
        let fit = report.ram_fit.expect("ram fit");
        assert!((fit.weight_bytes - 103_700_000.0).abs() < 1.0);
    }

    #[test]
    fn build_report_flags_oom_when_the_peak_exceeds_ram() {
        let mut ctx = context(None, "unavailable: test");
        ctx.params = 70_000_000_000;
        ctx.kv_per_token = kv_bytes_per_token(parse_arch("llama-3.1-70b").expect("preset"));
        ctx.ram_avail_bytes = Some(16e9);

        let report = build_report(&ctx, Quant::Q4_K_M).expect("report");
        let fit = report.ram_fit.expect("ram fit should be attached");
        assert!(!fit.fits, "70B Q4 must not fit in 16 GB");
        assert!(
            report
                .warnings
                .iter()
                .any(|warning| warning.starts_with("OOM:")),
            "warnings: {:?}",
            report.warnings
        );
    }

    #[test]
    fn build_report_marks_a_small_model_as_fitting() {
        let mut ctx = context(None, "unavailable: test");
        ctx.ram_avail_bytes = Some(16e9);

        let report = build_report(&ctx, Quant::Q4_K_M).expect("report");
        let fit = report.ram_fit.expect("ram fit should be attached");
        assert!(fit.fits, "135M Q4 should fit in 16 GB");
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    }

    #[test]
    fn build_report_attaches_intervals_and_confidence() {
        let ctx = context(Some(10.0), "test spread");
        let report = build_report(&ctx, Quant::Q4_K_M).expect("valid report");

        let expected = ctx
            .hw
            .predict_decode_tps(ctx.params, Quant::Q4_K_M.bytes_per_param())
            .expect("expected decode rate");
        assert!((report.decode_tps - expected).abs() < 1e-9);
        let (lo, hi) = (
            report.decode_tps_lo.expect("decode lo"),
            report.decode_tps_hi.expect("decode hi"),
        );
        assert!((lo - report.decode_tps * 0.9).abs() < 1e-9, "lo {lo}");
        assert!((hi - report.decode_tps * 1.1).abs() < 1e-9, "hi {hi}");
        assert!(report.prefill_ms_lo.is_some());
        assert!(report.prefill_ms_hi.is_some());

        let confidence = report.confidence.expect("confidence");
        assert_eq!(confidence.level, "medium");
        assert!(
            confidence.method.contains("10.0%"),
            "method: {}",
            confidence.method
        );
    }

    #[test]
    fn build_report_without_spread_leaves_bounds_none() {
        let ctx = context(None, "unavailable: quick probe");
        let report = build_report(&ctx, Quant::Q4_K_M).expect("valid report");

        assert_eq!(report.decode_tps_lo, None);
        assert_eq!(report.decode_tps_hi, None);
        assert_eq!(report.prefill_ms_lo, None);
        assert_eq!(report.prefill_ms_hi, None);

        let confidence = report.confidence.expect("confidence");
        assert_eq!(confidence.level, "unavailable");
        assert!(
            confidence.method.contains("unavailable"),
            "method: {}",
            confidence.method
        );
    }

    #[test]
    fn spread_from_bench_uses_the_full_read_kernel() {
        // read: median 20, best 22 => (22 - 20) / 20 = 10%.
        let bench = bench_with_e2e(55.6, 120.0);
        let spread = spread_from_bench(&bench).expect("full report spread");
        assert!((spread - 10.0).abs() < 1e-12, "got {spread}");
    }

    #[test]
    fn spread_from_quick_bench_is_unavailable() {
        let mut bench = bench_with_e2e(55.6, 120.0);
        bench.bandwidth = Some(BandwidthReport::Quick(ReadResult {
            read_gbps: 20.0,
            buffer_mib: 256,
            threads: 8,
            reps: 3,
        }));
        assert_eq!(spread_from_bench(&bench), None);
    }

    #[test]
    fn resolve_bandwidth_honours_explicit_spread_without_probing() {
        let resolved = resolve_bandwidth(Some(20.0), Some(13.6), None).expect("explicit override");
        assert_eq!(resolved.gbps, 20.0);
        assert_eq!(resolved.spread_pct, Some(13.6));
        assert!(
            resolved.method.contains("explicit --spread-pct"),
            "method: {}",
            resolved.method
        );
    }

    #[test]
    fn resolve_bandwidth_uses_full_bench_stats() {
        let bench = bench_with_e2e(55.6, 120.0);
        let resolved =
            resolve_bandwidth(Some(20.0), None, Some(&bench)).expect("bench spread should resolve");
        assert_eq!(resolved.gbps, 20.0);
        assert!((resolved.spread_pct.expect("spread") - 10.0).abs() < 1e-12);
        assert!(
            resolved.method.contains("--bench-json"),
            "method: {}",
            resolved.method
        );
    }

    #[test]
    fn resolve_bandwidth_without_stats_notes_the_override() {
        let resolved = resolve_bandwidth(Some(20.0), None, None).expect("override");
        assert_eq!(resolved.spread_pct, None);
        assert!(
            resolved.method.contains("--bandwidth-gbps"),
            "method: {}",
            resolved.method
        );
    }

    #[test]
    fn resolve_bandwidth_rejects_bad_explicit_spread() {
        for pct in [-1.0, 100.0, f64::NAN, f64::INFINITY] {
            assert!(
                resolve_bandwidth(Some(20.0), Some(pct), None).is_err(),
                "spread {pct} should be rejected"
            );
        }
    }

    #[test]
    fn render_json_keeps_the_single_quant_shape() {
        let report = build_report(&context(None, "unavailable: quick probe"), Quant::Q4_K_M)
            .expect("report");
        let json = render_json("135M", &[report]).expect("render");
        let value: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");

        assert!(value.get("configs").is_none(), "single shape: {json}");
        assert!(value.get("decode_tps").is_some(), "single shape: {json}");
        let back: EstimateReport = serde_json::from_str(&json).expect("deserialize single");
        assert_eq!(back.model, "135M");
    }

    #[test]
    fn render_json_wraps_multiple_configs() {
        let reports = vec![
            build_report(&context(None, "unavailable: quick probe"), Quant::Q4_K_M)
                .expect("report"),
            build_report(&context(None, "unavailable: quick probe"), Quant::Fp16).expect("report"),
        ];
        let json = render_json("135M", &reports).expect("render");
        let back: MultiEstimateReport =
            serde_json::from_str(&json).expect("deserialize multi-config");
        assert_eq!(back.configs.len(), 2);
        assert_eq!(back.model, "135M");
    }

    #[test]
    fn sort_by_decode_orders_fastest_first() {
        let mut reports = vec![
            EstimateReport::new("135M", Quant::Fp16, 50.0),
            EstimateReport::new("135M", Quant::Q4_K_M, 250.0),
            EstimateReport::new("135M", Quant::Q8_0, 100.0),
        ];
        sort_by_decode(&mut reports);
        assert_eq!(
            reports.iter().map(|r| r.quant).collect::<Vec<_>>(),
            vec![Quant::Q4_K_M, Quant::Q8_0, Quant::Fp16]
        );
    }
}
