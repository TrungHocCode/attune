//! Two-tier end-to-end verification of the top-K estimate ranking (M4 slice 4).
//!
//! Slice 1 ranks every surviving config with the roofline estimate. This
//! module lets the CLI measure the best few for real: it maps a
//! [`TuneConfig`] onto an [`E2eConfig`], runs the existing
//! [`attune_bench::e2e`] pipeline, and re-scores the measured configs with the
//! same [`Objective`] the estimate used.
//!
//! Two layers, deliberately separated:
//!
//! * **Pure** — [`e2e_config_for`] and [`rerank_with_e2e`] do no I/O, so the
//!   mapping and the re-score are unit-tested on canned numbers.
//! * **Orchestration** — [`run_verify_topk`] is the one function in this crate
//!   that spawns a process. It preflights the backend *once* (model readable,
//!   `llama-cli` resolvable, version parseable) before any slow run, then
//!   measures the top-K configs one at a time. A single config failing is a
//!   warning, never a failed sweep: that config keeps its estimate score.
//!
//! The whole path is opt-in (`attune tune --verify`); the default run stays
//! estimate-only, spawns nothing and keeps CI fast.

use std::cmp::Ordering;
use std::path::Path;

use attune_bench::e2e::{preflight, run_e2e, E2eConfig, E2eResult};
use attune_bench::llama::{is_readable_file, resolve_llama_cli};
use attune_bench::BenchError;

use crate::sweep::RankedConfig;
use crate::{Device, Objective, TuneConfig, TuneError};

/// Smallest context llama.cpp accepts (same floor as
/// [`E2eConfig::ctx_size`]).
const MIN_E2E_CTX: u32 = 32;

/// Relative score gap under which two estimates count as tied when picking
/// verify candidates.
const TIE_REL_EPS: f64 = 1e-6;

/// Result of [`run_verify_topk`]: the re-scored configs plus the non-fatal
/// notices from any config whose real run failed.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyOutcome {
    /// All ranked configs, best first. Measured entries carry
    /// [`RankedConfig::verified`] and [`RankedConfig::measured`]; the rest
    /// keep their estimate numbers.
    pub configs: Vec<RankedConfig>,
    /// One notice per config whose e2e run failed or produced no usable
    /// decode timing. Empty when every attempted run succeeded.
    pub warnings: Vec<String>,
    /// llama.cpp build reported by the first successful run (`--version`), or
    /// `None` when no run produced a measurement.
    pub engine_version: Option<String>,
}

/// Map a tune grid point onto the llama.cpp knobs [`run_e2e`] understands.
///
/// `n_threads` → `threads` (`0` means "let llama.cpp decide", so no `-t` flag
/// is emitted), `n_ctx` → `ctx_size` (clamped to `MIN_E2E_CTX`), and the
/// launch knobs a saved profile hands to `attune serve`: `n_batch`,
/// `n_ubatch`, the KV-cache types and flash attention. Without them every
/// verified config would run the same command line. The `-st` / `-v` flags
/// live in [`attune_bench::llama::COMMON_ARGS`] and are added by
/// [`attune_bench::e2e::build_e2e_args`].
pub fn e2e_config_for(
    config: &TuneConfig,
    model_path: &Path,
    prompt_tokens: usize,
    gen_tokens: u32,
) -> E2eConfig {
    e2e_config_for_with_device(config, model_path, prompt_tokens, gen_tokens, None)
}

/// Same as [`e2e_config_for`], but resolves the GPU knobs for a GPU config.
///
/// A CPU config always emits the portable CPU argv (no `-ngl`, no `-dev`); a
/// GPU config gets its exact layer count and the device id llama.cpp should
/// use. `device` is `None` for CPU configs and for a GPU run where the caller
/// could not resolve an id (llama.cpp then picks its default adapter).
pub fn e2e_config_for_with_device(
    config: &TuneConfig,
    model_path: &Path,
    prompt_tokens: usize,
    gen_tokens: u32,
    device: Option<&str>,
) -> E2eConfig {
    let gpu = config.n_gpu_layers > 0;
    E2eConfig {
        model: model_path.to_path_buf(),
        prompt_tokens,
        gen_tokens,
        threads: config.n_threads,
        ctx_size: config.n_ctx.max(MIN_E2E_CTX),
        n_batch: config.n_batch,
        n_ubatch: config.n_ubatch,
        cache_type_k: Some(config.cache_type_k.clone()),
        cache_type_v: Some(config.cache_type_v.clone()),
        flash_attn: config.flash_attn,
        // Explicitly disable offload for CPU candidates on GPU-capable builds.
        n_gpu_layers: Some(config.n_gpu_layers),
        device: if gpu {
            device.map(str::to_string)
        } else {
            None
        },
    }
}

/// Replace estimate numbers with measured ones and re-sort with the same
/// [`Objective`]. Measured configs rank first (by measured score), then the
/// unmeasured ones by estimate: the uncalibrated roofline over-predicts, so
/// mixing the two scales would put never-run configs on top.
///
/// `measured` is keyed by the exact [`TuneConfig`] that ran. Entries without a
/// complete measurement are copied through untouched, so a failed or truncated
/// e2e run never erases the estimate. Sorting is stable, so unmeasured configs
/// keep their relative estimate order among themselves.
///
/// The original score may include the near-ceiling RAM penalty applied by
/// [`crate::rank_by_estimate`], but [`RankedConfig`] does not store the ratio.
/// The penalty is therefore recovered as `estimate_raw − score` and carried
/// onto the measured score, so verification does not silently drop that nudge.
pub fn rerank_with_e2e(
    ranked: &[RankedConfig],
    measured: &[(TuneConfig, E2eResult)],
    objective: Objective,
) -> Vec<RankedConfig> {
    let mut updated: Vec<RankedConfig> = ranked
        .iter()
        .map(|entry| {
            let Some((_, result)) = measured.iter().find(|(config, _)| config == &entry.config)
            else {
                return entry.clone();
            };
            if !result.is_complete() {
                return entry.clone();
            }

            let score = rescore(entry, result.tok_s, result.ttft_ms, objective);
            let mut updated = entry.clone();
            updated.decode_tps = result.tok_s;
            updated.ttft_ms = result.ttft_ms;
            updated.score = score;
            updated.verified = true;
            updated.measured = Some(result.clone());
            updated
        })
        .collect();

    updated.sort_by(|a, b| {
        b.verified
            .cmp(&a.verified)
            .then(b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal))
    });
    updated
}

/// Pick the configs [`run_verify_topk`] measures, best first.
///
/// CPU configs are eligible when a CPU `llama-cli` is available; GPU configs
/// are eligible only when the caller supplied a GPU build (`include_gpu`),
/// because the CPU build cannot run `-ngl`. GPU candidates are taken first in
/// rank order (they usually dominate a GPU ranking), then CPU candidates.
///
/// The roofline's thread term is an approximation, and whole blocks of the
/// grid can still tie, so tied CPU configs are taken round-robin over distinct
/// `n_threads` (first of each thread count, then second, ...); the rest follow
/// in rank order. An untied ranking selects exactly its top `top_k`.
fn select_verify_candidates(
    ranked: &[RankedConfig],
    top_k: usize,
    include_gpu: bool,
) -> Vec<&RankedConfig> {
    let cpu: Vec<&RankedConfig> = ranked
        .iter()
        .filter(|entry| entry.device == Device::Cpu)
        .collect();
    let mut selected: Vec<&RankedConfig> = Vec::new();
    if include_gpu {
        selected.extend(
            ranked
                .iter()
                .filter(|entry| entry.device == Device::Gpu)
                .take(top_k),
        );
    }
    let remaining = top_k.saturating_sub(selected.len());
    let Some(best) = cpu.first() else {
        return selected;
    };
    if remaining == 0 {
        return selected;
    }
    let tolerance = best.score.abs() * TIE_REL_EPS;
    let tied = cpu
        .iter()
        .take_while(|entry| (best.score - entry.score).abs() <= tolerance)
        .count();

    // Stable sort by "how many earlier tied entries share my thread count".
    let mut tied_order: Vec<usize> = (0..tied).collect();
    tied_order.sort_by_key(|&index| {
        let threads = cpu[index].config.n_threads;
        cpu[..index]
            .iter()
            .filter(|entry| entry.config.n_threads == threads)
            .count()
    });

    selected.extend(
        tied_order
            .into_iter()
            .chain(tied..cpu.len())
            .take(remaining)
            .map(|index| cpu[index]),
    );
    selected
}

/// A GPU llama.cpp build and device id used to verify GPU configs.
#[derive(Debug, Clone, Copy)]
pub struct VerifyGpu<'a> {
    /// Path to a GPU `llama-cli` (a build that ships `ggml-vulkan`/`ggml-cuda`).
    pub cli: &'a Path,
    /// `-dev` id to pin (`Vulkan1`, `CUDA0`); `None` lets llama.cpp choose.
    pub device: Option<&'a str>,
}

/// Run the best `top_k` configs through a real llama.cpp e2e and fold the
/// measurements back into the ranking.
///
/// Configs tied on estimate are spread across thread counts first (see
/// [`select_verify_candidates`]). CPU configs use the CPU `llama-cli`; GPU
/// configs use the GPU build supplied in `gpu` and keep their `-ngl`/`-dev`
/// knobs. When no GPU build is supplied, GPU configs keep their estimate and
/// a warning says so.
///
/// Setup failures (unreadable model, no `llama-cli`, unparseable version) are
/// returned as [`TuneError`] before a single model load starts. A GPU setup
/// failure is different: it only warns and drops the GPU candidates, so a
/// broken GPU build never turns a CPU-verifiable tune into a failure. An
/// individual run failure after setup is also a warning: the affected config
/// keeps its estimate score and the sweep continues. `ctx_size` overrides each
/// config's `n_ctx` when supplied (the CLI's `--ctx`).
#[allow(clippy::too_many_arguments)]
pub fn run_verify_topk(
    ranked: &[RankedConfig],
    objective: Objective,
    top_k: usize,
    model_path: &Path,
    llama_cli: Option<&str>,
    prompt_tokens: usize,
    gen_tokens: u32,
    ctx_size: Option<u32>,
) -> Result<VerifyOutcome, TuneError> {
    run_verify_topk_with_gpu(
        ranked,
        objective,
        top_k,
        model_path,
        llama_cli,
        prompt_tokens,
        gen_tokens,
        ctx_size,
        None,
    )
}

/// [`run_verify_topk`] with an optional GPU backend for GPU candidates (#10).
#[allow(clippy::too_many_arguments)]
pub fn run_verify_topk_with_gpu(
    ranked: &[RankedConfig],
    objective: Objective,
    top_k: usize,
    model_path: &Path,
    llama_cli: Option<&str>,
    prompt_tokens: usize,
    gen_tokens: u32,
    ctx_size: Option<u32>,
    gpu: Option<VerifyGpu<'_>>,
) -> Result<VerifyOutcome, TuneError> {
    if top_k == 0 {
        return Err(TuneError::InvalidConfig("top_k must be > 0".to_string()));
    }
    if ranked.is_empty() {
        return Ok(VerifyOutcome {
            configs: Vec::new(),
            warnings: Vec::new(),
            engine_version: None,
        });
    }

    // Check the model before resolving the binary so a typo fails fast even on
    // a machine with no llama.cpp installed. `preflight` repeats this check
    // together with the version probe.
    if !is_readable_file(model_path) {
        return Err(TuneError::InvalidConfig(format!(
            "model `{}` is not a readable file",
            model_path.display()
        )));
    }
    let mut warnings = Vec::new();
    let has_gpu_configs = ranked.iter().any(|entry| entry.device == Device::Gpu);
    if has_gpu_configs && gpu.is_none() {
        warnings.push("GPU configs are not verified yet".to_string());
    }

    let candidates = select_verify_candidates(ranked, top_k, gpu.is_some());
    // A GPU build that cannot even report its version is treated like a failed
    // run: warn, drop the GPU candidates, keep the estimate. Setup failures of
    // the CPU build still fail the tune as before.
    let gpu_usable = match gpu {
        Some(gpu) if candidates.iter().any(|entry| entry.device == Device::Gpu) => {
            match preflight(gpu.cli, model_path) {
                Ok(_) => true,
                Err(err) => {
                    warnings.push(format!(
                        "GPU verification unavailable ({}); keeping the GPU estimate",
                        error_chain(&err)
                    ));
                    false
                }
            }
        }
        _ => gpu.is_some(),
    };
    let candidates: Vec<&RankedConfig> = candidates
        .into_iter()
        .filter(|entry| entry.device == Device::Cpu || gpu_usable)
        .collect();
    // Nothing measurable (all candidates are GPU configs and no GPU build was
    // supplied): keep the estimate ranking untouched.
    if candidates.is_empty() {
        return Ok(VerifyOutcome {
            configs: ranked.to_vec(),
            warnings,
            engine_version: None,
        });
    }

    let needs_cpu = candidates.iter().any(|entry| entry.device == Device::Cpu);
    let cpu_cli = if needs_cpu {
        let cli =
            resolve_llama_cli(llama_cli).map_err(|err| TuneError::Verify(error_chain(&err)))?;
        preflight(&cli, model_path).map_err(map_preflight)?;
        Some(cli)
    } else {
        None
    };

    let mut measured = Vec::with_capacity(candidates.len());

    for entry in candidates {
        let is_gpu = entry.device == Device::Gpu;
        let (cli, device): (&Path, Option<&str>) = match (is_gpu, &gpu) {
            (true, Some(gpu)) => (gpu.cli, gpu.device),
            (false, _) => match cpu_cli.as_deref() {
                Some(cli) => (cli, None),
                None => continue,
            },
            (true, None) => continue,
        };
        let mut config = e2e_config_for_with_device(
            &entry.config,
            model_path,
            prompt_tokens,
            gen_tokens,
            device,
        );
        if let Some(ctx) = ctx_size {
            config.ctx_size = ctx;
        }

        match run_e2e(cli, &config) {
            Ok(result) if result.is_complete() => {
                measured.push((entry.config.clone(), result));
            }
            Ok(result) => warnings.push(format!(
                "e2e verification of {} with `{}` produced no decode timing \
                 ({} prompt / {} gen tokens); keeping the estimate",
                config_label(&entry.config),
                cli.display(),
                result.prompt_tokens,
                result.eval_tokens,
            )),
            Err(err) => warnings.push(format!(
                "e2e verification of {} failed ({}); keeping the estimate",
                config_label(&entry.config),
                error_chain(&err),
            )),
        }
    }

    let engine_version = measured.first().map(|(_, result)| result.engine.clone());
    Ok(VerifyOutcome {
        configs: rerank_with_e2e(ranked, &measured, objective),
        warnings,
        engine_version,
    })
}

/// Turn a bench preflight error into a tune error. A bad model stays
/// [`TuneError::InvalidConfig`] so the CLI's message matches the estimate
/// path; everything else is a verification-setup failure.
fn map_preflight(err: BenchError) -> TuneError {
    match err {
        BenchError::InvalidConfig(message) => TuneError::InvalidConfig(message),
        other => TuneError::Verify(error_chain(&other)),
    }
}

/// Display plus every `source()` cause joined with ": ". Library errors keep
/// the cause out of Display, so flattening to a String must walk the chain.
fn error_chain(err: &dyn std::error::Error) -> String {
    let mut out = err.to_string();
    let mut cur = err.source();
    while let Some(cause) = cur {
        out.push_str(": ");
        out.push_str(&cause.to_string());
        cur = cause.source();
    }
    out
}

/// Re-score one config from new decode/TTFT numbers, preserving the estimate's
/// RAM penalty.
///
/// Shared by [`rerank_with_e2e`] (measured numbers) and
/// [`crate::sweep::calibrate_ranked`] (calibrated estimates): both replace the
/// decode/TTFT pair but must not silently drop the near-ceiling nudge.
pub(crate) fn rescore(
    entry: &RankedConfig,
    decode_tps: f64,
    ttft_ms: f64,
    objective: Objective,
) -> f64 {
    let estimate_raw = objective.score(entry.decode_tps, entry.ttft_ms, entry.fits, 0.0);
    let penalty = if estimate_raw.is_finite() && entry.score.is_finite() {
        (estimate_raw - entry.score).max(0.0)
    } else {
        0.0
    };
    objective.score(decode_tps, ttft_ms, entry.fits, 0.0) - penalty
}

/// Compact config identity used in warning messages.
fn config_label(config: &TuneConfig) -> String {
    format!(
        "{} ctx={} threads={} batch={} kv={}",
        config.quant.as_str(),
        config.n_ctx,
        config.n_threads,
        config.n_batch,
        config.cache_kv.as_str(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use attune_estimate::Quant;
    use std::path::PathBuf;

    fn ranked(config: TuneConfig, decode_tps: f64, ttft_ms: f64, score: f64) -> RankedConfig {
        RankedConfig {
            config,
            device: Device::Cpu,
            decode_tps,
            ttft_ms,
            fits: true,
            score,
            verified: false,
            measured: None,
            calibration: None,
            grid_index: 0,
        }
    }

    fn e2e(tok_s: f64, ttft_ms: f64) -> E2eResult {
        E2eResult {
            engine: "test".into(),
            model: "/m.gguf".into(),
            prompt_tokens: 32,
            eval_tokens: 8,
            ttft_ms,
            tpot_ms: 1_000.0 / tok_s,
            tok_s,
            ram_peak_bytes: 0,
            cpu_avg_pct: 0.0,
            power_avg_watts: None,
            elapsed_ms: 1.0,
            compute_buffer_bytes: None,
        }
    }

    #[test]
    fn e2e_config_for_maps_the_tune_fields() {
        let config = TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16);
        let mapped = e2e_config_for(&config, Path::new("/models/tiny.gguf"), 64, 16);

        assert_eq!(mapped.model, PathBuf::from("/models/tiny.gguf"));
        assert_eq!(mapped.prompt_tokens, 64);
        assert_eq!(mapped.gen_tokens, 16);
        assert_eq!(mapped.threads, 8);
        assert_eq!(mapped.ctx_size, 2_048);
        assert_eq!(mapped.n_batch, 512);
        assert_eq!(mapped.n_ubatch, 512);
        assert_eq!(mapped.cache_type_k.as_deref(), Some("f16"));
        assert_eq!(mapped.cache_type_v.as_deref(), Some("f16"));
        assert!(mapped.flash_attn);
        assert_eq!(mapped.n_gpu_layers, Some(0));
    }

    #[test]
    fn e2e_config_for_maps_gpu_layers_and_device() {
        let config = TuneConfig {
            n_gpu_layers: 37,
            ..TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16)
        };
        let mapped = e2e_config_for_with_device(
            &config,
            Path::new("/models/tiny.gguf"),
            64,
            16,
            Some("Vulkan1"),
        );
        assert_eq!(mapped.n_gpu_layers, Some(37));
        assert_eq!(mapped.device.as_deref(), Some("Vulkan1"));
        assert!(attune_bench::e2e::build_e2e_args(&mapped)
            .join(" ")
            .contains("-ngl 37"));

        // A CPU config ignores a device hint and explicitly disables offload.
        let cpu = TuneConfig::new(Quant::Q4_K_M, 2_048, 4, 512, Quant::Fp16);
        let mapped = e2e_config_for_with_device(&cpu, Path::new("/m.gguf"), 8, 4, Some("Vulkan1"));
        assert_eq!(mapped.n_gpu_layers, Some(0));
        assert_eq!(mapped.device, None);
        assert!(attune_bench::e2e::build_e2e_args(&mapped)
            .join(" ")
            .contains("-ngl 0"));
    }

    #[test]
    fn configs_differing_only_in_batch_or_kv_run_different_argv() {
        let base = TuneConfig::new(Quant::Q4_K_M, 2_048, 4, 128, Quant::Fp16);
        let other_batch = TuneConfig::new(Quant::Q4_K_M, 2_048, 4, 512, Quant::Fp16);
        let other_kv = TuneConfig::new(Quant::Q4_K_M, 2_048, 4, 128, Quant::Q8_0);
        let argv = |config: &TuneConfig| {
            attune_bench::e2e::build_e2e_args(&e2e_config_for(config, Path::new("/m.gguf"), 64, 16))
        };

        assert_ne!(argv(&base), argv(&other_batch));
        assert_ne!(argv(&base), argv(&other_kv));
    }

    #[test]
    fn e2e_config_for_clamps_ctx_and_keeps_zero_threads_meaningful() {
        let config = TuneConfig {
            n_ctx: 4,
            n_threads: 0,
            ..TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16)
        };
        let mapped = e2e_config_for(&config, Path::new("/m.gguf"), 8, 4);

        // 0 threads means "let llama.cpp decide": the e2e builder emits no -t.
        assert_eq!(mapped.threads, 0);
        // Context is clamped to the llama.cpp floor, raw and via the accessor.
        assert_eq!(mapped.ctx_size, MIN_E2E_CTX);
        assert_eq!(mapped.ctx_size(), MIN_E2E_CTX);
    }

    #[test]
    fn rerank_promotes_a_measured_config_over_the_estimate_winner() {
        let estimate_winner = TuneConfig::new(Quant::Q4_K_M, 2_048, 4, 512, Quant::Fp16);
        let estimate_runner_up = TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16);
        let ranked = [
            ranked(estimate_winner.clone(), 300.0, 100.0, 300.0),
            ranked(estimate_runner_up.clone(), 200.0, 200.0, 200.0),
        ];

        // The config that was second by estimate measured much better.
        let measured = [(estimate_runner_up.clone(), e2e(400.0, 40.0))];
        let reranked = rerank_with_e2e(&ranked, &measured, Objective::Throughput);

        assert_eq!(reranked[0].config, estimate_runner_up);
        assert!(reranked[0].verified);
        assert_eq!(reranked[0].decode_tps, 400.0);
        assert_eq!(reranked[0].ttft_ms, 40.0);
        assert!(reranked[0].score > reranked[1].score);
        assert!(reranked[0].measured.is_some());

        // The unmeasured config keeps its estimate score untouched.
        assert!(!reranked[1].verified);
        assert_eq!(reranked[1].config, estimate_winner);
        assert_eq!(reranked[1].decode_tps, 300.0);
        assert_eq!(reranked[1].score, 300.0);
    }

    #[test]
    fn rerank_ranks_measured_above_a_higher_unmeasured_estimate() {
        let unmeasured = TuneConfig::new(Quant::Q4_K_M, 2_048, 4, 512, Quant::Fp16);
        let run = TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16);
        let ranked = [
            ranked(unmeasured.clone(), 400.0, 100.0, 400.0),
            ranked(run.clone(), 200.0, 200.0, 200.0),
        ];

        // Measured 120 tok/s scores below the 400 estimate but was actually run.
        let measured = [(run.clone(), e2e(120.0, 40.0))];
        let reranked = rerank_with_e2e(&ranked, &measured, Objective::Throughput);

        assert_eq!(reranked[0].config, run);
        assert!(reranked[0].verified);
        assert!(reranked[0].score < reranked[1].score);
        assert_eq!(reranked[1].config, unmeasured);
    }

    #[test]
    fn select_spreads_tied_candidates_across_thread_counts() {
        // Grid order: threads outer, so the four -t 4 points come first.
        let tied: Vec<RankedConfig> = crate::expand_grid(
            &[Quant::Q4_K_M],
            &[2_048],
            &[4, 8],
            &[128, 512],
            &[Quant::Fp16, Quant::Q8_0],
        )
        .into_iter()
        .map(|config| ranked(config, 300.0, 100.0, 300.0))
        .collect();
        assert_eq!(tied.len(), 8);

        let threads = |top_k| {
            select_verify_candidates(&tied, top_k, false)
                .iter()
                .map(|entry| entry.config.n_threads)
                .collect::<Vec<_>>()
        };
        assert_eq!(threads(2), [4, 8]);
        assert_eq!(threads(3), [4, 8, 4]);
        assert_eq!(threads(20).len(), 8);

        // Within one thread count the estimate order is kept.
        let picked = select_verify_candidates(&tied, 4, false);
        assert_eq!(picked[0].config, tied[0].config);
        assert_eq!(picked[1].config, tied[4].config);
        assert_eq!(picked[2].config, tied[1].config);
    }

    #[test]
    fn select_verify_candidates_skips_gpu_configs() {
        let cpu_config = TuneConfig::new(Quant::Q4_K_M, 2_048, 4, 512, Quant::Fp16);
        let gpu_config = TuneConfig {
            n_gpu_layers: 18,
            ..cpu_config.clone()
        };
        let mut gpu = ranked(gpu_config.clone(), 1_000.0, 10.0, 1_000.0);
        gpu.device = Device::Gpu;
        let cpu = ranked(cpu_config.clone(), 300.0, 100.0, 300.0);
        let list = [gpu, cpu];

        let picked = select_verify_candidates(&list, 2, false);
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].config, cpu_config);

        // With a GPU backend the GPU candidate is eligible, and its top rank
        // wins the single slot.
        let picked = select_verify_candidates(&list, 1, true);
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].config, gpu_config);
    }

    #[test]
    fn select_keeps_rank_order_when_scores_differ() {
        let configs =
            crate::expand_grid(&[Quant::Q4_K_M], &[2_048], &[4, 8], &[128], &[Quant::Fp16]);
        let ranked_list = [
            ranked(configs[0].clone(), 300.0, 100.0, 300.0),
            ranked(
                TuneConfig {
                    n_batch: 512,
                    ..configs[0].clone()
                },
                290.0,
                100.0,
                290.0,
            ),
            ranked(configs[1].clone(), 280.0, 100.0, 280.0),
        ];

        let picked = select_verify_candidates(&ranked_list, 2, false);
        assert_eq!(picked.len(), 2);
        assert_eq!(picked[0].config, ranked_list[0].config);
        assert_eq!(picked[1].config, ranked_list[1].config);
        assert!(select_verify_candidates(&[], 2, true).is_empty());
    }

    #[test]
    fn rerank_ignores_an_incomplete_measurement() {
        let config = TuneConfig::new(Quant::Q4_K_M, 2_048, 4, 512, Quant::Fp16);
        let ranked = [ranked(config.clone(), 300.0, 100.0, 300.0)];
        let measured = [(config, e2e(0.0, 0.0))];

        let reranked = rerank_with_e2e(&ranked, &measured, Objective::Throughput);
        assert!(!reranked[0].verified);
        assert!(reranked[0].measured.is_none());
        assert_eq!(reranked[0].decode_tps, 300.0);
    }

    #[test]
    fn run_verify_topk_rejects_a_missing_model_without_spawning() {
        let config = TuneConfig::new(Quant::Q4_K_M, 2_048, 4, 512, Quant::Fp16);
        let ranked = [ranked(config, 300.0, 100.0, 300.0)];

        let err = run_verify_topk(
            &ranked,
            Objective::Throughput,
            1,
            Path::new("definitely-not-a-real-model.gguf"),
            None,
            32,
            8,
            Some(64),
        )
        .expect_err("a missing model must be rejected");

        assert!(
            matches!(err, TuneError::InvalidConfig(_)),
            "expected InvalidConfig, got {err:?}"
        );
        assert!(
            err.to_string().contains("not a readable file"),
            "message should name the model: {err}"
        );
    }

    #[test]
    fn run_verify_topk_rejects_zero_top_k() {
        let err = run_verify_topk(
            &[],
            Objective::Throughput,
            0,
            Path::new("/m.gguf"),
            None,
            32,
            8,
            None,
        )
        .expect_err("top_k = 0 must be rejected");
        assert!(matches!(err, TuneError::InvalidConfig(_)), "got {err:?}");
    }

    // ---- manual, real llama.cpp only --------------------------------------

    /// Mirrors `attune-bench`'s real-test policy: `#[ignore]` plus an env gate
    /// so CI (no llama.cpp, no model) can never run it. Run manually with:
    ///
    ///     ATTUNE_LLAMA_CLI=/path/to/llama-cli ATTUNE_TEST_MODEL=/path/to/tiny.gguf \
    ///         cargo test -p attune-tune -- --ignored verify::tests::real
    #[test]
    #[ignore = "manual: needs ATTUNE_LLAMA_CLI + ATTUNE_TEST_MODEL and a real llama.cpp build"]
    fn real_llama_cli_verifies_the_top_config() {
        let Some(model) = std::env::var_os(attune_bench::llama::ENV_TEST_MODEL) else {
            eprintln!("skipping: {} not set", attune_bench::llama::ENV_TEST_MODEL);
            return;
        };
        let model = PathBuf::from(model);
        let config = TuneConfig::new(Quant::Q4_K_M, 128, 2, 32, Quant::Fp16);
        let ranked = [ranked(config, 100.0, 500.0, 100.0)];

        let outcome = run_verify_topk(
            &ranked,
            Objective::Throughput,
            1,
            &model,
            None,
            16,
            4,
            Some(128),
        )
        .expect("real e2e verification should run");

        assert_eq!(outcome.configs.len(), 1);
        let verified = &outcome.configs[0];
        assert!(
            verified.verified,
            "top config was not measured: {outcome:?}"
        );
        assert!(verified.decode_tps > 0.0, "measured tok/s must be positive");
        let measured = verified.measured.as_ref().expect("measured block recorded");
        assert!(measured.is_complete());
        println!("{verified:?}");
    }
}

#[cfg(test)]
mod error_chain_tests {
    use super::*;

    #[test]
    fn error_chain_shows_each_cause_once() {
        let err = BenchError::LlamaSpawn {
            cli: "x".to_string(),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "gone"),
        };
        assert_eq!(error_chain(&err), "failed to run `x`: gone");
    }
}
