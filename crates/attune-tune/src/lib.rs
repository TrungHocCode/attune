//! attune-tune — estimate-only config ranking (M4 slice 1) plus the slice-2
//! full grid, pruning and star ranking.
//!
//! The sweep itself is pure: it expands a grid of [`TuneConfig`] points,
//! prunes candidates that cannot run, predicts the rest with the
//! `attune-estimate` roofline math, and ranks the results for one
//! [`Objective`]. It never detects hardware or writes output — the CLI
//! supplies every live input and owns the rendering. The one exception is the
//! opt-in [`verify`] module (M4 slice 4), which spawns `llama-cli` to measure
//! the top-K configs for real and re-scores them.
//!
//! The JSON contract is [`report::TuneReport`]; evolve it with
//! `serde(default)` like `attune-hal` / `attune-bench` / `attune-estimate`,
//! never by silently retyping fields.
//!
//! **Scope:** decode is the weights-only roofline (no `Arch`, so no KV-cache
//! term) and TTFT is the prefill of the prompt (clamped to `n_ctx`). RAM fit and the
//! near-ceiling score penalty therefore count weights only. Slice 3 adds
//! [`export`], which turns the winning config into an `attune-profile`
//! document; slice 4 adds [`verify`], the optional e2e measurement of the
//! top-K configs; slice 5 adds [`sweep::calibrate_ranked`], which applies one
//! bench-fitted eta pair uniformly to every ranked config.

pub mod config;
pub mod context;
pub mod error;
pub mod export;
pub mod objective;
pub mod recommend;
pub mod report;
pub mod sweep;
pub mod verify;

pub use config::{expand_full_grid, expand_full_grid_with_quants, TuneConfig, FULL_GRID_CAP};
pub use context::{grow_context, CHAT_CTX_CAP};
pub use error::TuneError;
pub use export::{from_best, hardware_fingerprint, ProfileInputs};
pub use objective::{ram_penalty, stars, tpot_ms_from_tps, Objective};
pub use report::{ContextPlan, TuneReport};
pub use sweep::{
    calibrate_ranked, expand_grid, gpu_configs, prune, rank_by_estimate, select_configs, Device,
    GpuTarget, PruneReason, RankedConfig, ThreadShape, TuneModel, E_CORE_WEIGHT,
};
pub use verify::{
    e2e_config_for, e2e_config_for_with_device, rerank_with_e2e, run_verify_topk,
    run_verify_topk_with_gpu, VerifyGpu, VerifyOutcome,
};

/// Schema stamped on every [`TuneReport`] so consumers can tell this M4
/// document from anything older.
pub const SCHEMA: &str = "attune-tune/1";

/// Estimated GPU prefill throughput in decimal TFLOP/s when no measurement is
/// available. Based on an RTX 4050 Laptop Vulkan run.
pub const GPU_PREFILL_TFLOPS: f64 = 15.0;
