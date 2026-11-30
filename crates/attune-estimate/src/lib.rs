//! attune-estimate — performance prediction (M3).
//!
//! Slice 1 ships the roofline **decode** core: parse a model size + quant,
//! combine it with measured bandwidth, and report a predicted decode rate.
//! Slice 2 adds **prefill / TTFT**, the memory/compute **ridge** (`AI* =
//! FLOPS / BW`) and **bottleneck classification**. Slice 3 adds **calibration**
//! from a measured bench. Slice 4 closes M3 with **confidence intervals**
//! derived from the measured bandwidth spread plus the **multi-config** report
//! contract.
//!
//! The JSON contract is [`report::EstimateReport`]; evolve it with
//! `serde(default)` like `attune-hal` / `attune-bench`, never by silently
//! retyping fields.

pub mod bottleneck;
pub mod calibrate;
pub mod error;
pub mod gpu;
pub mod model;
pub mod prefill;
pub mod report;
pub mod roofline;

pub use bottleneck::{classify, decode_ai, prefill_ai, ridge_ai};
pub use calibrate::{
    apply_decode, apply_prefill, calibrate_with_bench, clamped, fit_eta, parse_bench_report,
    BenchCalibration, CalibratedInputs, MAX_ETA, MIN_ETA,
};
pub use error::EstimateError;
pub use gpu::{
    compute_buffer_bytes, default_compute_buffer_bytes, gpu_bandwidth_gbps, host_resident_bytes,
    max_gpu_layers, offload_layers, predict_split_decode_tps, vram_needed_bytes,
    ComputeBufferSource, SplitInputs, VramFit, COMPUTE_BUFFER_BASE_MIB,
    COMPUTE_BUFFER_PER_TOKEN_MIB, GPU_DECODE_EFFICIENCY, GPU_RESIDENT_WEIGHT_FRACTION,
    VRAM_SAFETY_MARGIN_BYTES,
};
pub use model::{
    cache_is_fresh, cache_path, decode_weight_bytes, fetch_config, is_gguf_file, is_hf_id,
    kv_bytes_per_token, kv_elem_bytes, kv_filled_tokens, kv_total_bytes, moe_active_params,
    moe_active_params_for_arch, parse_arch, parse_config_json, parse_model, parse_params,
    parse_quants, probe_gguf, probe_gguf_file, probe_gguf_prefix, read_cache, resolve_hf_model,
    weight_bytes_for, working_params, write_cache, Arch, CachedConfig, ConfigSource, FetchedConfig,
    GgufFacts, GgufPrefix, GgufProbe, KvLayerMix, ModelEntry, ModelSpec, MoeSpec, Quant,
    ResolvedHfModel, ARCH_PRESETS, ARCH_PRESET_MOE, BITS_PER_WEIGHT, CACHE_DIR, CACHE_FILE,
    CACHE_MAX_AGE_SECS, FETCH_TIMEOUT_SECS, MAX_HEADER_BYTES, MODEL_CATALOG,
    SLIDING_KV_LAYER_FRACTION,
};
pub use prefill::{predict_prefill_ms, predict_prefill_ms_quant};
pub use report::{
    interval, spread_pct_from_stats, Bottleneck, CalibrationReport, Confidence, EstimateInputs,
    EstimateReport, GpuPlanInfo, MultiEstimateReport, RamFit,
};
pub use roofline::{
    predict_decode_tps, predict_decode_tps_from_bytes, predict_decode_tps_with_kv, HwInputs,
};

/// Schema stamped on every [`EstimateReport`] so consumers can tell a
/// slice-1 (M3) document from anything older.
pub const SCHEMA: &str = "attune-estimate/1";
