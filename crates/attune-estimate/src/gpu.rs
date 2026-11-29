//! GPU + CPU split prediction (M7 slice 3A).
//!
//! A model with `n_gpu_layers` of its layers on the GPU and the rest on the
//! CPU is memory-bound on both devices during decode (see the "M7 GPU spike"
//! in `docs/benchmark-methodology.md`). Per generated token the GPU streams
//! its share of the weights and KV cache from VRAM, and the CPU streams the
//! remaining share from RAM; the two proceed concurrently, so the time per
//! token is the *sum* of the two streaming times:
//!
//! ```text
//! t = (weights + kv) × frac     / vram_bandwidth      (GPU layers)
//!   + (weights + kv) × (1-frac) / ram_bandwidth       (CPU layers)
//! tok/s = 1 / t
//! ```
//!
//! Everything here is pure: it takes plain bandwidth numbers (GB/s) and byte
//! counts. Wiring in the detected GPU, the benchmarked CPU bandwidth and the
//! VRAM footprint is the caller's job (`tune`/`recommend`).

use serde::{Deserialize, Serialize};

use crate::EstimateError;

/// Share of the quoted VRAM bandwidth llama.cpp reaches during decode.
/// Measured on the reference RTX 4050 Laptop 6 GB (192 GB/s nominal): an 8B
/// Q4_K_M fully offloaded decodes at 34.6 tok/s × 5.03 GB ≈ 174 GB/s (≈0.9),
/// a 4B at 61.5 × 2.5 GB ≈ 154 GB/s (≈0.8). Use the middle: 0.85.
pub const GPU_DECODE_EFFICIENCY: f64 = 0.85;

/// VRAM kept free above the model so the desktop/driver and transient
/// allocations cannot push the split over the edge. The spike showed 30 layers
/// of the 14B left ~280 MB free and misbehaved; ~512 MiB is the safe margin.
pub const VRAM_SAFETY_MARGIN_BYTES: u64 = 512 * 1024 * 1024;

/// Share of the GGUF weights that actually lands in VRAM when a layer is
/// offloaded. llama.cpp keeps the token-embedding table in host memory, so
/// about 8% of the file (vocab × hidden) never reaches the GPU: measured ~8%
/// for Qwen3 4B/8B and Qwen2.5 14B in the M7 spike. The remainder (weights and
/// KV) scales with the offloaded layer fraction.
pub const GPU_RESIDENT_WEIGHT_FRACTION: f64 = 0.92;

/// Number of layers llama.cpp can offload for a model with `n_layers`
/// repeating blocks.
///
/// `-ngl` counts the output layer on top of the repeating blocks, so a model
/// whose blocks all fit is launched with `-ngl n_layers + 1`. Capping at
/// `n_layers` leaves the (large) output layer on the CPU: measured on the
/// reference RTX 4050 Laptop (Vulkan, flash-attn, f16 KV, ctx 4096), Qwen3 4B
/// decodes at 44.3 tok/s with `-ngl 36` vs 57.6 at full offload, and Qwen3 8B
/// at 25.5 vs 33.4 tok/s.
pub fn offload_layers(n_layers: u32) -> u32 {
    n_layers.saturating_add(1)
}

/// Theoretical VRAM bandwidth in GB/s for known GPUs.
///
/// Matched case-insensitively by substring, longest entry first so the laptop
/// SKUs win over their desktop namesakes (`RTX 3060 Laptop` before `RTX 3060`)
/// and the Ti suffix wins over the base card (`RTX 4060 Ti` before `RTX 4060`).
const GPU_BANDWIDTH_TABLE: &[(&str, f64)] = &[
    ("RTX 4050 Laptop", 192.0),
    ("RTX 4060 Laptop", 256.0),
    ("RTX 4070 Laptop", 256.0),
    ("RTX 4080 Laptop", 432.0),
    ("RTX 4090 Laptop", 576.0),
    ("RTX 4060 Ti", 288.0),
    ("RTX 4060", 272.0),
    ("RTX 4070", 504.0),
    ("RTX 4080", 717.0),
    ("RTX 4090", 1008.0),
    ("RTX 3050", 224.0),
    ("RTX 3060 Laptop", 336.0),
    ("RTX 3060", 360.0),
    ("RTX 3070", 448.0),
    ("RTX 3080", 760.0),
    ("RTX 3090", 936.0),
];

/// Look up the theoretical VRAM bandwidth (GB/s) for a GPU name.
///
/// Matching is case-insensitive and by substring, preferring the longest
/// table entry so `RTX 3060 Laptop` is not mistaken for `RTX 3060`. Returns
/// `None` for an unknown name so the caller can fall back to a measured value.
pub fn gpu_bandwidth_gbps(name: &str) -> Option<f64> {
    let needle = name.to_ascii_lowercase();
    let mut best: Option<(&str, f64)> = None;
    for &(label, bw) in GPU_BANDWIDTH_TABLE {
        if needle.contains(&label.to_ascii_lowercase()) {
            let longer = best.is_none_or(|(prev, _)| label.len() > prev.len());
            if longer {
                best = Some((label, bw));
            }
        }
    }
    best.map(|(_, bw)| bw)
}

/// Inputs to a GPU/CPU split decode prediction.
///
/// All bandwidths are *effective* (already multiplied by the device's decode
/// efficiency or calibrated): the GPU side should pass
/// `table_bandwidth * GPU_DECODE_EFFICIENCY`, the CPU side the measured RAM
/// bandwidth from the existing calibration path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitInputs {
    /// Total model weight footprint in bytes (e.g. the GGUF file size).
    pub weight_bytes: f64,
    /// Number of transformer layers in the model.
    pub n_layers: u32,
    /// Number of layers offloaded to the GPU (`0..=n_layers + 1`; the `+ 1`
    /// is the output layer, see [`offload_layers`]).
    pub gpu_layers: u32,
    /// KV-cache bytes read per generated token (filled context).
    pub kv_bytes: f64,
    /// Effective VRAM bandwidth in decimal GB/s.
    pub vram_gbps: f64,
    /// Effective system-RAM bandwidth in decimal GB/s.
    pub ram_gbps: f64,
}

/// Predict decode throughput (tok/s) for a GPU/CPU layer split.
///
/// GPU and CPU layers stream concurrently during decode, so the time per
/// token is the sum of the two streaming times. With `gpu_layers == 0` this
/// reduces exactly to the CPU-only roofline for the same bytes.
pub fn predict_split_decode_tps(inputs: &SplitInputs) -> Result<f64, EstimateError> {
    if inputs.n_layers == 0 {
        return Err(EstimateError::InvalidModel(
            "layer count must be > 0".to_string(),
        ));
    }
    if !inputs.weight_bytes.is_finite() || inputs.weight_bytes <= 0.0 {
        return Err(EstimateError::InvalidModel(
            "model weight footprint must be finite and > 0".to_string(),
        ));
    }
    if !inputs.kv_bytes.is_finite() || inputs.kv_bytes < 0.0 {
        return Err(EstimateError::BadHw(format!(
            "KV bytes must be finite and >= 0, got {}",
            inputs.kv_bytes
        )));
    }
    if !inputs.vram_gbps.is_finite() || inputs.vram_gbps <= 0.0 {
        return Err(EstimateError::BadHw(format!(
            "VRAM bandwidth must be finite and > 0 GB/s, got {}",
            inputs.vram_gbps
        )));
    }
    if !inputs.ram_gbps.is_finite() || inputs.ram_gbps <= 0.0 {
        return Err(EstimateError::BadHw(format!(
            "RAM bandwidth must be finite and > 0 GB/s, got {}",
            inputs.ram_gbps
        )));
    }

    let frac = split_fraction(inputs.gpu_layers, inputs.n_layers);
    let total_bytes = inputs.weight_bytes + inputs.kv_bytes;
    let vram_secs = total_bytes * frac / (inputs.vram_gbps * 1e9);
    let ram_secs = total_bytes * (1.0 - frac) / (inputs.ram_gbps * 1e9);
    let secs = vram_secs + ram_secs;

    if !secs.is_finite() || secs <= 0.0 {
        return Err(EstimateError::BadHw(format!(
            "prediction is not a finite positive time, got {secs}"
        )));
    }
    let tps = 1.0 / secs;
    if !tps.is_finite() || tps <= 0.0 {
        return Err(EstimateError::BadHw(format!(
            "prediction is not a finite positive number, got {tps}"
        )));
    }
    Ok(tps)
}

/// Fraction of the offloadable layers on the GPU, clamped to `0..=1`.
///
/// The denominator is [`offload_layers`] (blocks plus the output layer), so
/// offloading every layer the model has reaches exactly `1.0`.
fn split_fraction(gpu_layers: u32, n_layers: u32) -> f64 {
    if n_layers == 0 {
        return 0.0;
    }
    let offloadable = offload_layers(n_layers);
    gpu_layers.min(offloadable) as f64 / offloadable as f64
}

/// VRAM needed to hold `gpu_layers` of the model: the GPU-resident share of
/// the weights (see [`GPU_RESIDENT_WEIGHT_FRACTION`]), the offloaded share of
/// the KV cache, plus the fixed compute buffer.
pub fn vram_needed_bytes(
    weight_bytes: f64,
    n_layers: u32,
    gpu_layers: u32,
    kv_total_bytes: f64,
    compute_buffer_bytes: f64,
) -> f64 {
    let frac = split_fraction(gpu_layers, n_layers);
    (weight_bytes * GPU_RESIDENT_WEIGHT_FRACTION + kv_total_bytes) * frac + compute_buffer_bytes
}

/// Host (system-RAM) bytes for a GPU config: the weights that stay on the host
/// (the embedding table plus the layers left on the CPU) and the CPU-resident
/// share of the KV cache. This is the RAM twin of [`vram_needed_bytes`] and
/// must stay in sync with it; the CPU path adds no extra fixed overhead.
pub fn host_resident_bytes(
    weight_bytes: f64,
    n_layers: u32,
    gpu_layers: u32,
    kv_total_bytes: f64,
) -> f64 {
    let frac = split_fraction(gpu_layers, n_layers);
    weight_bytes * (1.0 - GPU_RESIDENT_WEIGHT_FRACTION * frac) + kv_total_bytes * (1.0 - frac)
}

/// Base of the compute-buffer fallback, in MiB: 150 MiB at `n_ctx = 0`.
pub const COMPUTE_BUFFER_BASE_MIB: f64 = 150.0;

/// Per-context-token part of the compute-buffer fallback, in MiB.
pub const COMPUTE_BUFFER_PER_TOKEN_MIB: f64 = 0.05;

/// Estimated llama.cpp compute buffer for a context of `n_ctx` tokens:
/// 150 MiB base plus 0.05 MiB per context token.
///
/// Measured in the GPU spike; the earlier 300 MiB + 0.1 MiB/token estimate was
/// about twice the real usage and needlessly kept layers on the CPU. This is
/// the *fallback*: when a `bench --device gpu` log carries llama.cpp's own
/// `compute buffer size = … MiB` line, [`compute_buffer_bytes`] uses that
/// measured value instead and the report says so.
pub fn default_compute_buffer_bytes(n_ctx: u32) -> f64 {
    const MIB: f64 = 1024.0 * 1024.0;
    COMPUTE_BUFFER_BASE_MIB * MIB + COMPUTE_BUFFER_PER_TOKEN_MIB * MIB * n_ctx as f64
}

/// Compute buffer to plan with: llama.cpp's measured value when a bench log
/// supplied one, else the documented [`default_compute_buffer_bytes`] formula.
///
/// The measured value is only trusted when it is finite and positive; a
/// mis-parsed or absent log therefore degrades to the fallback instead of
/// producing a nonsense VRAM budget.
pub fn compute_buffer_bytes(n_ctx: u32, measured_bytes: Option<f64>) -> f64 {
    measured_bytes
        .filter(|bytes| bytes.is_finite() && *bytes > 0.0)
        .unwrap_or_else(|| default_compute_buffer_bytes(n_ctx))
}

/// Whether a compute-buffer figure came from llama.cpp's own log or the
/// documented fallback formula. Echoed in reports so the VRAM fit is never
/// dressed up as a measurement it is not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeBufferSource {
    /// Parsed from a verbose llama.cpp log (`compute buffer size = …`).
    Measured,
    /// [`default_compute_buffer_bytes`]: 150 MiB + 0.05 MiB/token.
    #[default]
    Estimated,
}

impl ComputeBufferSource {
    /// Human label used by the pretty output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Estimated => "estimated",
        }
    }
}

/// VRAM footprint of one GPU config versus the free VRAM it was planned for.
///
/// The numbers are the ones [`max_gpu_layers`] and [`vram_needed_bytes`]
/// already use, surfaced so a user can see *how close* a config is to the
/// edge (`free − needed`) instead of only a yes/no fit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VramFit {
    /// Offloaded weight share in bytes.
    #[serde(default)]
    pub weight_bytes: f64,
    /// Offloaded KV-cache share in bytes.
    #[serde(default)]
    pub kv_bytes: f64,
    /// Compute buffer in bytes (measured or estimated, see `source`).
    #[serde(default)]
    pub compute_buffer_bytes: f64,
    /// `weight_bytes + kv_bytes + compute_buffer_bytes`.
    #[serde(default)]
    pub needed_bytes: f64,
    /// Free VRAM the plan started from.
    #[serde(default)]
    pub free_bytes: f64,
    /// `free_bytes - VRAM_SAFETY_MARGIN_BYTES`, what the layers may use.
    #[serde(default)]
    pub budget_bytes: f64,
    /// `budget_bytes - needed_bytes`; negative means it does not fit.
    #[serde(default)]
    pub margin_bytes: f64,
    /// Layers actually offloaded (`0..=n_layers + 1`).
    #[serde(default)]
    pub gpu_layers: u32,
    /// `n_layers + 1`, the most llama.cpp can offload.
    #[serde(default)]
    pub offloadable_layers: u32,
    /// True when `needed_bytes <= budget_bytes`.
    #[serde(default)]
    pub fits: bool,
    /// Whether the compute buffer was measured or estimated.
    #[serde(default)]
    pub compute_buffer_source: ComputeBufferSource,
}

impl VramFit {
    /// Build a fit check for one GPU config, or `None` when an input is
    /// unusable (zero layers/free VRAM or a non-finite footprint).
    pub fn new(
        weight_bytes: f64,
        n_layers: u32,
        gpu_layers: u32,
        kv_total_bytes: f64,
        compute_buffer_bytes: f64,
        compute_buffer_source: ComputeBufferSource,
        free_bytes: u64,
    ) -> Option<Self> {
        if n_layers == 0
            || !weight_bytes.is_finite()
            || weight_bytes < 0.0
            || !kv_total_bytes.is_finite()
            || kv_total_bytes < 0.0
            || !compute_buffer_bytes.is_finite()
            || compute_buffer_bytes < 0.0
            || free_bytes == 0
        {
            return None;
        }
        let offloadable = offload_layers(n_layers);
        let gpu_layers = gpu_layers.min(offloadable);
        let frac = split_fraction(gpu_layers, n_layers);
        let offloaded_weights = weight_bytes * GPU_RESIDENT_WEIGHT_FRACTION * frac;
        let offloaded_kv = kv_total_bytes * frac;
        let needed_bytes = offloaded_weights + offloaded_kv + compute_buffer_bytes;
        let free = free_bytes as f64;
        let budget_bytes = free - VRAM_SAFETY_MARGIN_BYTES as f64;
        let margin_bytes = budget_bytes - needed_bytes;
        if !needed_bytes.is_finite() {
            return None;
        }
        Some(Self {
            weight_bytes: offloaded_weights,
            kv_bytes: offloaded_kv,
            compute_buffer_bytes,
            needed_bytes,
            free_bytes: free,
            budget_bytes,
            margin_bytes,
            gpu_layers,
            offloadable_layers: offloadable,
            fits: needed_bytes <= budget_bytes,
            compute_buffer_source,
        })
    }

    /// Warning text for a config that does not fit, or `None` when it does.
    pub fn warning(&self) -> Option<String> {
        (!self.fits).then(|| {
            format!(
                "VRAM over budget: needs {:.2} GB, budget {:.2} GB (free {:.2} GB − {:.2} GB margin, {})",
                self.needed_bytes / 1e9,
                self.budget_bytes / 1e9,
                self.free_bytes / 1e9,
                VRAM_SAFETY_MARGIN_BYTES as f64 / 1e9,
                self.compute_buffer_source.as_str(),
            )
        })
    }
}

/// Largest number of GPU layers (`0..=n_layers + 1`) whose VRAM footprint fits
/// in `vram_free_bytes` minus [`VRAM_SAFETY_MARGIN_BYTES`].
///
/// The upper bound is [`offload_layers`]: llama.cpp can also put the output
/// layer on the GPU, and leaving it on the CPU costs about 30% decode on the
/// reference laptop. Returns `0` if even a single layer does not fit. Weights
/// and the KV cache scale with the offloaded fraction; the compute buffer does
/// not.
pub fn max_gpu_layers(
    weight_bytes: f64,
    n_layers: u32,
    kv_total_bytes: f64,
    compute_buffer_bytes: f64,
    vram_free_bytes: u64,
) -> u32 {
    if n_layers == 0 {
        return 0;
    }
    let offloadable = offload_layers(n_layers);
    let budget = vram_free_bytes as f64 - VRAM_SAFETY_MARGIN_BYTES as f64;
    if !budget.is_finite() || budget <= 0.0 {
        return 0;
    }
    let total_offload = weight_bytes * GPU_RESIDENT_WEIGHT_FRACTION + kv_total_bytes;
    if !total_offload.is_finite() || total_offload <= 0.0 {
        return 0;
    }

    // needed(g) = total_offload × g/(n_layers + 1) + compute_buffer <= budget
    let per_layer = total_offload / f64::from(offloadable);
    let headroom = budget - compute_buffer_bytes;
    if !per_layer.is_finite() || per_layer <= 0.0 {
        return 0;
    }
    if headroom <= 0.0 {
        return 0;
    }
    let fit = (headroom / per_layer).floor();
    if !fit.is_finite() || fit <= 0.0 {
        return 0;
    }
    (fit as u32).min(offloadable)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RTX_4050_EFFECTIVE: f64 = 192.0 * GPU_DECODE_EFFICIENCY;
    const RAM_GBPS: f64 = 36.0;

    fn within(got: f64, want: f64, pct: f64) -> bool {
        (got - want).abs() / want <= pct
    }

    #[test]
    fn bandwidth_table_matches_known_gpus() {
        assert_eq!(
            gpu_bandwidth_gbps("NVIDIA GeForce RTX 4050 Laptop GPU"),
            Some(192.0)
        );
        assert_eq!(gpu_bandwidth_gbps("rtx 4090"), Some(1008.0));
        assert_eq!(
            gpu_bandwidth_gbps("NVIDIA RTX 3060 Laptop GPU"),
            Some(336.0)
        );
    }

    #[test]
    fn laptop_and_ti_names_win_over_desktop_base() {
        // Laptop SKU must not be read as its desktop namesake.
        assert_eq!(gpu_bandwidth_gbps("RTX 4060 Laptop GPU"), Some(256.0));
        assert_eq!(gpu_bandwidth_gbps("RTX 4060"), Some(272.0));
        // Ti suffix must win over the base card.
        assert_eq!(gpu_bandwidth_gbps("RTX 4060 Ti"), Some(288.0));
    }

    #[test]
    fn unknown_gpu_is_none() {
        assert_eq!(gpu_bandwidth_gbps("Intel Arc A770"), None);
        assert_eq!(gpu_bandwidth_gbps(""), None);
    }

    #[test]
    fn zero_gpu_layers_matches_cpu_only_roofline() {
        let inputs = SplitInputs {
            weight_bytes: 8_988_110_976.0,
            n_layers: 48,
            gpu_layers: 0,
            kv_bytes: 805_306_368.0,
            vram_gbps: RTX_4050_EFFECTIVE,
            ram_gbps: RAM_GBPS,
        };
        let split = predict_split_decode_tps(&inputs).expect("split");
        let cpu_only =
            crate::predict_decode_tps_from_bytes(inputs.weight_bytes, RAM_GBPS, inputs.kv_bytes, 1)
                .expect("cpu roofline");
        assert!(
            (split - cpu_only).abs() < 1e-9,
            "split {split} vs cpu {cpu_only}"
        );
    }

    #[test]
    fn qwen25_14b_28_layers_matches_spike() {
        // 7.4 tok/s measured (CUDA) / 7.0 (Vulkan); additive model -> 7.35.
        let inputs = SplitInputs {
            weight_bytes: 8_988_110_976.0,
            n_layers: 48,
            gpu_layers: 28,
            kv_bytes: 0.0,
            vram_gbps: RTX_4050_EFFECTIVE,
            ram_gbps: RAM_GBPS,
        };
        let tps = predict_split_decode_tps(&inputs).expect("predict");
        assert!(within(tps, 7.4, 0.15), "got {tps} tok/s, want ~7.4");
    }

    #[test]
    fn qwen25_14b_20_layers_matches_spike() {
        // 4.9 tok/s measured. The purely additive model lands ~5.9: real
        // partial splits pay extra CPU/GPU overlap overhead, so allow 25%.
        let inputs = SplitInputs {
            weight_bytes: 8_988_110_976.0,
            n_layers: 48,
            gpu_layers: 20,
            kv_bytes: 0.0,
            vram_gbps: RTX_4050_EFFECTIVE,
            ram_gbps: RAM_GBPS,
        };
        let tps = predict_split_decode_tps(&inputs).expect("predict");
        assert!(within(tps, 4.9, 0.25), "got {tps} tok/s, want ~4.9");
    }

    #[test]
    fn qwen3_8b_full_offload_matches_spike() {
        // 34.6 tok/s measured (CUDA); additive model -> 32.5. Full offload is
        // 37 layers (36 blocks + the output layer).
        let inputs = SplitInputs {
            weight_bytes: 5_027_783_488.0,
            n_layers: 36,
            gpu_layers: offload_layers(36),
            kv_bytes: 0.0,
            vram_gbps: RTX_4050_EFFECTIVE,
            ram_gbps: RAM_GBPS,
        };
        let tps = predict_split_decode_tps(&inputs).expect("predict");
        assert!(within(tps, 34.6, 0.15), "got {tps} tok/s, want ~34.6");
    }

    #[test]
    fn qwen3_4b_full_offload_matches_spike() {
        // 61.4 tok/s measured (CUDA); additive model -> 65.4.
        let inputs = SplitInputs {
            weight_bytes: 2_497_281_120.0,
            n_layers: 36,
            gpu_layers: offload_layers(36),
            kv_bytes: 0.0,
            vram_gbps: RTX_4050_EFFECTIVE,
            ram_gbps: RAM_GBPS,
        };
        let tps = predict_split_decode_tps(&inputs).expect("predict");
        assert!(within(tps, 61.4, 0.25), "got {tps} tok/s, want ~61.4");
    }

    #[test]
    fn offload_layers_counts_the_output_layer() {
        assert_eq!(offload_layers(36), 37);
        assert_eq!(offload_layers(48), 49);
        // Nothing offloaded is still the CPU-only path.
        let all_on_gpu = SplitInputs {
            weight_bytes: 5_027_783_488.0,
            n_layers: 36,
            gpu_layers: 37,
            kv_bytes: 0.0,
            vram_gbps: RTX_4050_EFFECTIVE,
            ram_gbps: RAM_GBPS,
        };
        let tps = predict_split_decode_tps(&all_on_gpu).expect("predict");
        let vram_only = 5_027_783_488.0 / (RTX_4050_EFFECTIVE * 1e9);
        assert!(
            (tps - 1.0 / vram_only).abs() < 1e-6,
            "37/37 must leave nothing on the CPU, got {tps} tok/s"
        );
        // 36/37 is a split, so it is slower than full offload.
        let one_short = SplitInputs {
            gpu_layers: 36,
            ..all_on_gpu
        };
        let split = predict_split_decode_tps(&one_short).expect("predict");
        assert!(split < tps, "split {split} vs full {tps}");
    }

    #[test]
    fn rejects_bad_split_inputs() {
        let good = SplitInputs {
            weight_bytes: 8_988_110_976.0,
            n_layers: 48,
            gpu_layers: 28,
            kv_bytes: 0.0,
            vram_gbps: RTX_4050_EFFECTIVE,
            ram_gbps: RAM_GBPS,
        };
        for bad in [
            SplitInputs {
                n_layers: 0,
                ..good
            },
            SplitInputs {
                weight_bytes: 0.0,
                ..good
            },
            SplitInputs {
                weight_bytes: f64::NAN,
                ..good
            },
            SplitInputs {
                vram_gbps: 0.0,
                ..good
            },
            SplitInputs {
                ram_gbps: -1.0,
                ..good
            },
            SplitInputs {
                kv_bytes: -1.0,
                ..good
            },
        ] {
            assert!(
                predict_split_decode_tps(&bad).is_err(),
                "{bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn compute_buffer_scales_with_context() {
        let at_4096 = default_compute_buffer_bytes(4096);
        assert!((at_4096 - (150.0 + 0.05 * 4096.0) * 1024.0 * 1024.0).abs() < 1e-6);
        assert!(default_compute_buffer_bytes(8192) > at_4096);
    }

    #[test]
    fn measured_compute_buffer_wins_over_the_formula() {
        let measured = 512.0 * 1024.0 * 1024.0;
        assert!((compute_buffer_bytes(4096, Some(measured)) - measured).abs() < 1e-9);
        // A bad measurement degrades to the documented fallback.
        for bad in [None, Some(0.0), Some(-1.0), Some(f64::NAN)] {
            let got = compute_buffer_bytes(4096, bad);
            assert!((got - default_compute_buffer_bytes(4096)).abs() < 1e-9);
        }
    }

    #[test]
    fn vram_fit_reports_the_free_minus_needed_margin() {
        let kv = 805_306_368.0;
        let weight = 8_988_110_976.0;
        let compute = default_compute_buffer_bytes(4096);
        let free = 5_921 * 1024 * 1024;
        let fit = VramFit::new(
            weight,
            48,
            28,
            kv,
            compute,
            ComputeBufferSource::Estimated,
            free,
        )
        .expect("fit");
        assert_eq!(fit.gpu_layers, 28);
        assert_eq!(fit.offloadable_layers, 49);
        let frac = 28.0 / 49.0;
        assert!(
            (fit.needed_bytes - ((weight * GPU_RESIDENT_WEIGHT_FRACTION + kv) * frac + compute))
                .abs()
                < 1e-6
        );
        assert!((fit.margin_bytes - (fit.budget_bytes - fit.needed_bytes)).abs() < 1e-6);
        assert!(fit.fits);
        assert!(fit.warning().is_none());
    }

    #[test]
    fn vram_fit_flags_an_over_budget_config() {
        let free = 2_000 * 1024 * 1024;
        let fit = VramFit::new(
            8_000_000_000.0,
            48,
            49,
            0.0,
            400_000_000.0,
            ComputeBufferSource::Measured,
            free,
        )
        .expect("fit");
        assert!(!fit.fits);
        let warning = fit.warning().expect("over budget warning");
        assert!(warning.contains("VRAM over budget"), "{warning}");
        assert!(warning.contains("measured"), "{warning}");
    }

    #[test]
    fn vram_fit_rejects_unusable_inputs() {
        assert!(VramFit::new(1.0, 0, 0, 0.0, 0.0, ComputeBufferSource::Estimated, 1).is_none());
        assert!(VramFit::new(1.0, 1, 0, 0.0, 0.0, ComputeBufferSource::Estimated, 0).is_none());
    }

    #[test]
    fn vram_needed_scales_weights_and_kv_with_fraction() {
        // 24 of the 49 offloadable layers (48 blocks + the output layer).
        let frac = 24.0 / 49.0;
        let needed = vram_needed_bytes(6_000.0, 48, 24, 1_000.0, 500.0);
        let want = (6_000.0 * GPU_RESIDENT_WEIGHT_FRACTION + 1_000.0) * frac + 500.0;
        assert!((needed - want).abs() < 1e-9, "got {needed}");
    }

    #[test]
    fn host_resident_keeps_embeddings_and_cpu_layers() {
        // Full offload: only the ~8% host-resident weight share remains.
        let host = host_resident_bytes(6_000.0, 48, offload_layers(48), 1_000.0);
        assert!((host - 6000.0 * (1.0 - GPU_RESIDENT_WEIGHT_FRACTION)).abs() < 1e-9);
        // No offload: the whole model lives in RAM, like the CPU path.
        let all = host_resident_bytes(6_000.0, 48, 0, 1_000.0);
        assert!((all - 7_000.0).abs() < 1e-9, "got {all}");
        // Half: the CPU layers plus the embedding share, and half the KV.
        let frac = 24.0 / 49.0;
        let half = host_resident_bytes(6_000.0, 48, 24, 1_000.0);
        let want = 6_000.0 * (1.0 - GPU_RESIDENT_WEIGHT_FRACTION * frac) + 1_000.0 * (1.0 - frac);
        assert!((half - want).abs() < 1e-9, "got {half}");
    }

    #[test]
    fn max_layers_8b_fits_all() {
        // Weights + Qwen3 8B KV at ctx 4096 (~576 MiB) fit the ~5.4 GiB free
        // the spike reported, so every layer is offloaded: 36 blocks plus the
        // output layer = 37.
        let kv = 36.0 * 8.0 * 128.0 * 2.0 * 2.0 * 4096.0;
        assert_eq!(kv, 603_979_776.0);
        let g = max_gpu_layers(5_027_783_488.0, 36, kv, 0.0, 5_921 * 1024 * 1024);
        assert_eq!(g, 37);
    }

    #[test]
    fn max_layers_8b_fits_all_with_compute_buffer() {
        // At ctx 4096 the full 37 layers fit even after the compute buffer.
        let kv = 36.0 * 8.0 * 128.0 * 2.0 * 2.0 * 4096.0;
        let g = max_gpu_layers(
            5_027_783_488.0,
            36,
            kv,
            default_compute_buffer_bytes(4096),
            5_921 * 1024 * 1024,
        );
        assert_eq!(g, 37);
    }

    #[test]
    fn max_layers_4b_fits_all() {
        // Qwen3 4B: weights + KV are far below the 5.4 GiB budget, so every
        // layer (36 blocks + output) is offloaded.
        let kv = 36.0 * 8.0 * 128.0 * 2.0 * 2.0 * 4096.0;
        let g = max_gpu_layers(
            2_497_281_120.0,
            36,
            kv,
            default_compute_buffer_bytes(4096),
            5_921 * 1024 * 1024,
        );
        assert_eq!(g, 37);
    }

    #[test]
    fn max_layers_14b_lands_in_spike_range() {
        // Qwen2.5-14B at ctx 4096: 48 × 8 × 128 × 2 × 2 × 4096 = 805 MB KV.
        // Measured safe: 28 layers used 5.5 GB; 30 layers left only ~280 MB.
        let kv = 48.0 * 8.0 * 128.0 * 2.0 * 2.0 * 4096.0;
        assert_eq!(kv, 805_306_368.0);
        let g = max_gpu_layers(
            8_988_110_976.0,
            48,
            kv,
            default_compute_buffer_bytes(4096),
            5_921 * 1024 * 1024,
        );
        assert!((27..=30).contains(&g), "got {g}, want 27..=30");
        assert!(g < offload_layers(48), "the 14B must stay a split");
    }

    #[test]
    fn max_layers_zero_when_nothing_fits() {
        let g = max_gpu_layers(8_988_110_976.0, 48, 0.0, 0.0, VRAM_SAFETY_MARGIN_BYTES);
        assert_eq!(g, 0);
    }

    #[test]
    fn max_layers_respects_safety_margin() {
        // Only 2 bytes over the safety margin are free, less than one
        // 10-byte layer, so nothing can be offloaded.
        let free = VRAM_SAFETY_MARGIN_BYTES + 2;
        let g = max_gpu_layers(10.0, 1, 0.0, 0.0, free);
        assert_eq!(g, 0, "2 bytes of headroom cannot hold a 10-byte layer");
    }
}
