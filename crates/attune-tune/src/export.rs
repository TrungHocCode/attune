//! Export the winning [`TuneConfig`] as an `attune-profile` document
//! (M4 slice 3).
//!
//! `attune-tune` owns this adapter because it already knows the swept config
//! and its predicted numbers; `attune-profile` stays a leaf and owns only the
//! schema. The CLI supplies the live inputs (fingerprint, model identity,
//! engine version) and owns the file write.
//!
//! Note: `Profile` is defined in `attune-profile`, and Rust forbids an inherent
//! `impl Profile` in a downstream crate (orphan rule). The plan's
//! `Profile::from_best` is therefore exposed as the free function
//! [`from_best`].

use attune_estimate::Quant;
use attune_profile::{now_unix, Fallbacks, LoadConfig, Profile, RamFallback, PROFILE_VERSION};

use crate::{tpot_ms_from_tps, TuneConfig};

/// Inputs the CLI supplies that do not come from the swept [`TuneConfig`].
#[derive(Debug, Clone)]
pub struct ProfileInputs<'a> {
    /// Profile name recorded in the document.
    pub name: &'a str,
    /// Readable hardware fingerprint, see [`hardware_fingerprint`].
    pub fingerprint: &'a str,
    /// Engine version/build, or an honest `unknown` marker when no llama.cpp
    /// binary was inspected.
    pub engine_version: &'a str,
    /// Model path or catalog label.
    pub model_path: &'a str,
    /// Weight format of the winning config.
    pub quant: Quant,
    /// Weight size in bytes (weights only).
    pub size_bytes: u64,
    /// Expected peak RAM in decimal GB (weights only in slice 3).
    pub ram_peak_gb: f64,
    /// Confidence in the prediction, `0.0..=1.0`.
    pub confidence: f64,
    /// Download source for a catalog model (profile v2); `None` for a local
    /// file or `--params`.
    pub source: Option<attune_profile::ModelSource>,
}

/// Build a versioned profile from the winning config and its prediction.
///
/// `decode_tps` and `ttft_ms` come straight from the best [`crate::RankedConfig`].
/// The profile records a halved context as the RAM fallback and no draft model
/// (speculative decoding is M6).
pub fn from_best(
    config: &TuneConfig,
    decode_tps: f64,
    ttft_ms: f64,
    inputs: &ProfileInputs<'_>,
) -> Profile {
    let fallback_n_ctx = (config.n_ctx / 2).max(256);

    Profile {
        profile_version: PROFILE_VERSION,
        name: inputs.name.to_string(),
        created_at: now_unix(),
        hardware_fingerprint: inputs.fingerprint.to_string(),
        engine: attune_profile::Engine {
            name: "llama.cpp".to_string(),
            version: inputs.engine_version.to_string(),
            variant: "cpu".to_string(),
        },
        model: attune_profile::ModelConfig {
            path: inputs.model_path.to_string(),
            quant: inputs.quant.as_str().to_string(),
            size_bytes: inputs.size_bytes,
            source: inputs.source.clone(),
        },
        load_config: LoadConfig {
            n_ctx: config.n_ctx,
            n_batch: config.n_batch,
            n_ubatch: config.n_ubatch,
            n_gpu_layers: config.n_gpu_layers,
            mmap: config.mmap,
            mlock: config.mlock,
            flash_attn: config.flash_attn,
            cache_type_k: config.cache_type_k.clone(),
            cache_type_v: config.cache_type_v.clone(),
            numa: config.numa.clone(),
            // GPU placement is wired in slice 4B.
            gpu_name: None,
        },
        compute_config: attune_profile::ComputeConfig {
            n_threads: config.n_threads,
            // The slice-2 grid only sweeps one thread count; mirror it for the
            // prompt batch so the profile does not claim a second value the
            // tuner never measured.
            n_threads_batch: config.n_threads,
            cpu_affinity: config.cpu_affinity.clone(),
        },
        sampling_defaults: Some(attune_profile::SamplingDefaults::default()),
        expected_performance: attune_profile::ExpectedPerformance {
            ttft_ms,
            tpot_ms: tpot_ms_from_tps(decode_tps),
            tok_s: decode_tps,
            ram_peak_gb: inputs.ram_peak_gb,
            confidence: inputs.confidence,
        },
        measured_performance: None,
        fallbacks: Fallbacks {
            if_ram_insufficient: Some(Box::new(RamFallback {
                n_ctx: fallback_n_ctx,
            })),
        },
        draft_model: None,
    }
}

/// Build a readable, non-cryptographic hardware fingerprint.
///
/// Format: `brand|physical_cores|simd|total_ram_bytes`, e.g.
/// `AMD Ryzen 9 7950X|16|AVX2, AVX-512F|33500000000`. This is deliberately not
/// a hash: it needs no extra dependency and a human can spot why two machines
/// differ. Treat it as an identity hint, not a security token.
pub fn hardware_fingerprint(
    brand: &str,
    physical_cores: u32,
    simd: &str,
    total_ram_bytes: u64,
) -> String {
    hardware_fingerprint_with_gpu(brand, physical_cores, simd, total_ram_bytes, None)
}

/// Like [`hardware_fingerprint`], but records the GPU for GPU profiles.
///
/// Appends `|<name>|<vram GiB rounded>` when `gpu` is `Some`, e.g.
/// `AMD Ryzen 9 7950X|16|AVX2|33500000000|NVIDIA GeForce RTX 4050 Laptop GPU|6`.
/// CPU profiles pass `None` and keep the four-part fingerprint byte-for-byte.
pub fn hardware_fingerprint_with_gpu(
    brand: &str,
    physical_cores: u32,
    simd: &str,
    total_ram_bytes: u64,
    gpu: Option<(&str, u64)>,
) -> String {
    let base = format!(
        "{}|{}|{}|{}",
        brand.trim(),
        physical_cores,
        simd.trim(),
        total_ram_bytes
    );
    match gpu {
        Some((name, vram_bytes)) => {
            let vram_gib = (vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)).round() as u64;
            format!("{base}|{}|{vram_gib}", name.trim())
        }
        None => base,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> TuneConfig {
        TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16)
    }

    fn inputs() -> ProfileInputs<'static> {
        ProfileInputs {
            name: "test-profile",
            fingerprint: "cpu|8|avx2|16000000000",
            engine_version: "unknown (estimate-only)",
            model_path: "models/tiny.gguf",
            quant: Quant::Q4_K_M,
            size_bytes: 82_600_000,
            ram_peak_gb: 0.0826,
            confidence: 0.5,
            source: None,
        }
    }

    #[test]
    fn from_best_maps_the_winning_config() {
        let profile = from_best(&config(), 250.0, 120.0, &inputs());

        assert_eq!(profile.profile_version, PROFILE_VERSION);
        assert_eq!(profile.name, "test-profile");
        assert_eq!(profile.model.quant, "q4_k_m");
        assert_eq!(profile.model.size_bytes, 82_600_000);
        assert_eq!(profile.load_config.n_ctx, 2_048);
        assert_eq!(profile.load_config.n_batch, 512);
        assert_eq!(profile.load_config.n_ubatch, 512);
        assert_eq!(profile.load_config.cache_type_k, "f16");
        assert_eq!(profile.load_config.cache_type_v, "f16");
        assert_eq!(profile.compute_config.n_threads, 8);
        assert_eq!(profile.compute_config.n_threads_batch, 8);
        assert!((profile.expected_performance.tok_s - 250.0).abs() < 1e-9);
        assert!((profile.expected_performance.tpot_ms - 4.0).abs() < 1e-9);
        assert!((profile.expected_performance.ttft_ms - 120.0).abs() < 1e-9);
        assert!(profile.draft_model.is_none());
        let fallback = profile
            .fallbacks
            .if_ram_insufficient
            .as_ref()
            .expect("fallback recorded");
        assert_eq!(fallback.n_ctx, 1_024);
    }

    #[test]
    fn from_best_roundtrips_through_json() {
        let profile = from_best(&config(), 250.0, 120.0, &inputs());
        let json = serde_json::to_string(&profile).expect("serialize profile");
        let back: Profile = serde_json::from_str(&json).expect("parse profile");
        assert_eq!(back.model, profile.model);
        assert_eq!(back.load_config, profile.load_config);
        assert_eq!(back.fallbacks, profile.fallbacks);
        assert!((back.expected_performance.tok_s - 250.0).abs() < 1e-9);
    }

    #[test]
    fn fingerprint_is_stable_for_the_same_input() {
        let first = hardware_fingerprint(
            " AMD Ryzen 9 7950X ",
            16,
            " AVX2, AVX-512F ",
            33_500_000_000,
        );
        let second = hardware_fingerprint(
            " AMD Ryzen 9 7950X ",
            16,
            " AVX2, AVX-512F ",
            33_500_000_000,
        );
        assert_eq!(first, second);
        assert_eq!(first, "AMD Ryzen 9 7950X|16|AVX2, AVX-512F|33500000000");
    }

    #[test]
    fn cpu_fingerprint_is_unchanged_by_the_gpu_entry_point() {
        assert_eq!(
            hardware_fingerprint_with_gpu(
                " AMD Ryzen 9 7950X ",
                16,
                " AVX2 ",
                33_500_000_000,
                None
            ),
            "AMD Ryzen 9 7950X|16|AVX2|33500000000"
        );
        assert_eq!(
            hardware_fingerprint("AMD Ryzen 9 7950X", 16, "AVX2", 33_500_000_000),
            hardware_fingerprint_with_gpu("AMD Ryzen 9 7950X", 16, "AVX2", 33_500_000_000, None)
        );
    }

    #[test]
    fn gpu_fingerprint_appends_the_name_and_rounded_vram() {
        assert_eq!(
            hardware_fingerprint_with_gpu(
                "AMD Ryzen 9 7950X",
                16,
                "AVX2",
                33_500_000_000,
                Some((" NVIDIA GeForce RTX 4050 Laptop GPU ", 6_442_450_944)),
            ),
            "AMD Ryzen 9 7950X|16|AVX2|33500000000|NVIDIA GeForce RTX 4050 Laptop GPU|6"
        );
    }

    #[test]
    fn source_lands_in_the_profile() {
        let source = attune_profile::ModelSource {
            repo: "Qwen/Qwen3-8B-GGUF".to_string(),
            file: "Qwen3-8B-Q4_K_M.gguf".to_string(),
            revision: "rev".to_string(),
            sha256: "d".repeat(64),
            size: 5,
        };
        let mut with_source = inputs();
        with_source.source = Some(source.clone());
        let profile = from_best(&config(), 10.0, 100.0, &with_source);
        assert_eq!(profile.model.source, Some(source));
        assert_eq!(
            from_best(&config(), 10.0, 100.0, &inputs()).model.source,
            None
        );
    }
}
