//! The versioned profile JSON contract (M4 slice 3).
//!
//! Every struct uses `#[serde(default)]` so a document written by a newer
//! Attune still parses here (unknown fields are ignored by serde) and a
//! document written by an older one gains the new defaults. The defaults are
//! documented llama.cpp values, not silent zeroes, wherever a zero would be
//! unusable.
//!
//! `created_at` is a Unix epoch second rather than an ISO string so the crate
//! needs no `chrono`/time dependency. [`now_unix`] supplies it.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::{ProfileError, PROFILE_VERSION};

/// Default context window when a profile omits `load_config.n_ctx`.
pub const DEFAULT_N_CTX: u32 = 2_048;
/// Default prompt batch size when a profile omits `load_config.n_batch`.
pub const DEFAULT_N_BATCH: u32 = 512;
/// Default micro-batch size when a profile omits `load_config.n_ubatch`.
pub const DEFAULT_N_UBATCH: u32 = 128;
/// Default fallback context when an old profile has no fallbacks block.
pub const DEFAULT_FALLBACK_N_CTX: u32 = 2_048;

/// Current Unix epoch time in whole seconds.
///
/// A clock before the epoch (or an unusable system clock) yields `0` rather
/// than panicking; the field is metadata, not a validation input.
pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// One reusable inference profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Profile {
    /// Always [`PROFILE_VERSION`] for documents written by this crate.
    pub profile_version: u32,
    /// Human-readable profile name.
    pub name: String,
    /// Creation time as a Unix epoch second.
    pub created_at: u64,
    /// Readable, non-cryptographic hardware fingerprint. See
    /// `attune_tune::export::hardware_fingerprint`.
    pub hardware_fingerprint: String,
    /// Inference engine and its version.
    pub engine: Engine,
    /// Weights the profile was tuned for.
    pub model: ModelConfig,
    /// Flags applied when the model is loaded.
    pub load_config: LoadConfig,
    /// Flags that can be changed without a model reload.
    pub compute_config: ComputeConfig,
    /// Default sampling parameters for requests. Omitted from JSON when the
    /// profile has never chosen them, so the launcher emits no sampling flags
    /// (llama.cpp's own defaults apply).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling_defaults: Option<SamplingDefaults>,
    /// Predicted performance this profile was ranked on.
    pub expected_performance: ExpectedPerformance,
    /// Real numbers the proxy measured while serving this profile (#12). Added
    /// after v3 without a version bump: old documents parse with `None` and
    /// new documents only write the key once a reply has been measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_performance: Option<MeasuredPerformance>,
    /// Degraded modes to try when validation fails.
    pub fallbacks: Fallbacks,
    /// Optional draft model for speculative decoding (M6). Omitted from JSON
    /// when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_model: Option<DraftConfig>,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            profile_version: PROFILE_VERSION,
            name: String::new(),
            created_at: 0,
            hardware_fingerprint: String::new(),
            engine: Engine::default(),
            model: ModelConfig::default(),
            load_config: LoadConfig::default(),
            compute_config: ComputeConfig::default(),
            sampling_defaults: None,
            expected_performance: ExpectedPerformance::default(),
            measured_performance: None,
            fallbacks: Fallbacks::default(),
            draft_model: None,
        }
    }
}

impl Profile {
    /// Parse a profile document. Missing fields fall back to the struct
    /// defaults; use [`crate::migrate_value`] first when the document may be
    /// older than [`PROFILE_VERSION`].
    pub fn from_json_str(input: &str) -> Result<Self, ProfileError> {
        let input = input.strip_prefix('\u{feff}').unwrap_or(input);
        Ok(serde_json::from_str(input)?)
    }

    /// Serialize the profile as pretty JSON.
    pub fn to_json_string(&self) -> Result<String, ProfileError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Placement implied by the load config: `"gpu"` when at least one layer
    /// is offloaded, otherwise `"cpu"`.
    pub fn device(&self) -> &str {
        if self.load_config.n_gpu_layers > 0 {
            "gpu"
        } else {
            "cpu"
        }
    }
}

/// Inference engine identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Engine {
    /// Engine name, e.g. `llama.cpp`.
    pub name: String,
    /// Engine version/build, or an explicit `unknown` marker when the
    /// estimate-only path did not inspect a binary.
    pub version: String,
    /// llama.cpp build variant (`cpu`, `vulkan`, `cuda12`). v3; serves the
    /// profile with the build it was tuned against. `auto` lets serving
    /// select an installed GPU build for a profile estimated without one.
    #[serde(default = "cpu")]
    pub variant: String,
}

fn cpu() -> String {
    "cpu".to_string()
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            name: "llama.cpp".to_string(),
            version: "unknown".to_string(),
            variant: cpu(),
        }
    }
}

/// Weights the profile was tuned for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    /// Path or catalog label of the weights.
    pub path: String,
    /// Weight format name (`q4_k_m`, `q8_0`, ...).
    pub quant: String,
    /// Weight file size in bytes (weights only; no KV cache).
    pub size_bytes: u64,
    /// Where the file can be downloaded (v2). `serve` fetches a missing
    /// model from here; hand-written and v1 profiles have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<ModelSource>,
}

/// A pinned Hugging Face file: enough to download and verify it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSource {
    pub repo: String,
    pub file: String,
    /// Repo commit the file is pinned to.
    pub revision: String,
    /// Lowercase hex SHA-256 of the file.
    pub sha256: String,
    pub size: u64,
}

impl ModelSource {
    /// Download URL pinned to the revision.
    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repo, self.revision, self.file
        )
    }

    /// Portable `model.path` for this file inside the attune home dir.
    pub fn home_path(&self) -> String {
        format!("{HOME_PREFIX}models/{}/{}", self.repo, self.file)
    }
}

/// Prefix `model.path` uses for files inside the attune home dir, so one
/// profile works on machines with different home dirs.
pub const HOME_PREFIX: &str = "~/.attune/";

/// Render a path for humans with portable `/` separators.
///
/// Catalog paths already use `~/.attune/models/...`, while Windows
/// `Path::display()` uses `\`; mixing both in one report looks broken and is
/// awkward to copy. Windows accepts `/`, so normalizing is safe there. Unix
/// paths are left untouched because `\` can be a legal filename character.
pub fn display_path(path: &std::path::Path) -> String {
    let text = path.to_string_lossy();
    if cfg!(windows) {
        text.replace('\\', "/")
    } else {
        text.into_owned()
    }
}

/// Expand a leading [`HOME_PREFIX`] against `home`; any other path is kept.
pub fn expand_home(path: &str, home: &std::path::Path) -> std::path::PathBuf {
    match path.strip_prefix(HOME_PREFIX) {
        Some(rest) => home.join(rest),
        None => std::path::PathBuf::from(path),
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            path: String::new(),
            quant: "q4_k_m".to_string(),
            size_bytes: 0,
            source: None,
        }
    }
}

/// Load-time llama.cpp flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoadConfig {
    /// Context window in tokens (`-c`).
    pub n_ctx: u32,
    /// Prompt batch size (`-b`).
    pub n_batch: u32,
    /// Physical micro-batch size (`--ubatch-size`).
    pub n_ubatch: u32,
    /// Layers offloaded to the GPU (`-ngl`).
    pub n_gpu_layers: u32,
    /// Memory-map the weights (`--no-mmap` when false).
    pub mmap: bool,
    /// Lock weights in RAM (`--mlock`).
    pub mlock: bool,
    /// Enable flash attention (`-fa`).
    pub flash_attn: bool,
    /// KV K-cache format (`--cache-type-k`).
    pub cache_type_k: String,
    /// KV V-cache format (`--cache-type-v`).
    pub cache_type_v: String,
    /// NUMA policy (`--numa`).
    pub numa: String,
    /// GPU model name from detect (v3), e.g.
    /// `NVIDIA GeForce RTX 4050 Laptop GPU`. The llama.cpp `-dev` id is
    /// resolved at serve time and is not stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_name: Option<String>,
}

impl Default for LoadConfig {
    fn default() -> Self {
        Self {
            n_ctx: DEFAULT_N_CTX,
            n_batch: DEFAULT_N_BATCH,
            n_ubatch: DEFAULT_N_UBATCH,
            n_gpu_layers: 0,
            mmap: true,
            mlock: false,
            flash_attn: true,
            cache_type_k: "q8_0".to_string(),
            cache_type_v: "q8_0".to_string(),
            numa: "local".to_string(),
            gpu_name: None,
        }
    }
}

/// Flags that do not require a model reload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ComputeConfig {
    /// Worker threads (`-t`).
    pub n_threads: u32,
    /// Threads used by the prompt batch (`-tb`).
    pub n_threads_batch: u32,
    /// CPU affinity mask/range, when a launcher should pin threads. Omitted
    /// from JSON when absent; the M4 args mapper leaves pinning to M5.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_affinity: Option<String>,
}

impl Default for ComputeConfig {
    fn default() -> Self {
        Self {
            n_threads: 1,
            n_threads_batch: 1,
            cpu_affinity: None,
        }
    }
}

/// Request sampling defaults (llama.cpp defaults).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingDefaults {
    /// Sampling temperature.
    pub temperature: f64,
    /// Nucleus sampling probability.
    pub top_p: f64,
    /// Top-k cutoff.
    pub top_k: u32,
    /// Repetition penalty.
    pub repeat_penalty: f64,
}

impl Default for SamplingDefaults {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            repeat_penalty: 1.1,
        }
    }
}

/// Predicted performance the profile was ranked on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExpectedPerformance {
    /// Time to first token in milliseconds.
    pub ttft_ms: f64,
    /// Time per output token in milliseconds (`1000 / tok_s`).
    pub tpot_ms: f64,
    /// Decode throughput in tokens/second.
    pub tok_s: f64,
    /// Expected peak RAM in decimal GB (weights only in slice 3).
    pub ram_peak_gb: f64,
    /// Confidence in the prediction, `0.0..=1.0`.
    pub confidence: f64,
}

impl Default for ExpectedPerformance {
    fn default() -> Self {
        Self {
            ttft_ms: 0.0,
            tpot_ms: 0.0,
            tok_s: 0.0,
            ram_peak_gb: 0.0,
            confidence: 0.0,
        }
    }
}

/// Real serving numbers measured at the proxy (#12).
///
/// `attune run`/`serve` fills this after the first chat/serve session from the
/// proxy's metrics snapshot — the same TTFT/TPOT/tok/s windows a client reads
/// at `GET /v1/metrics`. It is a *measurement*, not a prediction: correction
/// heuristics and re-ranking come later, so this block is only persisted and
/// displayed for now.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MeasuredPerformance {
    /// Mean decode throughput in tokens/second.
    pub tok_s: f64,
    /// Mean time-to-first-token in milliseconds.
    pub ttft_ms: f64,
    /// Mean time per output token in milliseconds.
    pub tpot_ms: f64,
    /// Number of completed requests the means cover.
    pub samples: u64,
    /// Where it was measured: `chat` (`attune run`) or `serve`.
    pub source: String,
    /// Recording time as a Unix epoch second.
    pub measured_at: u64,
}

impl Default for MeasuredPerformance {
    fn default() -> Self {
        Self {
            tok_s: 0.0,
            ttft_ms: 0.0,
            tpot_ms: 0.0,
            samples: 0,
            source: String::new(),
            measured_at: 0,
        }
    }
}

/// Degraded modes to try when validation warns.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Fallbacks {
    /// Smaller context to try when the expected peak does not fit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub if_ram_insufficient: Option<Box<RamFallback>>,
}

/// The only fallback slice 3 records: a smaller context window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RamFallback {
    /// Context window to retry with.
    pub n_ctx: u32,
}

impl Default for RamFallback {
    fn default() -> Self {
        Self {
            n_ctx: DEFAULT_FALLBACK_N_CTX,
        }
    }
}

/// Draft model for speculative decoding (reserved for M6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DraftConfig {
    /// Draft model path or catalog label.
    pub model: String,
    /// Number of draft tokens per step.
    pub draft_k: u32,
    /// Measured acceptance rate, `0.0..=1.0`.
    pub acceptance_rate: f64,
}

impl Default for DraftConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            draft_k: 4,
            acceptance_rate: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Profile {
        Profile {
            name: "test-profile".to_string(),
            created_at: 1_700_000_000,
            hardware_fingerprint: "cpu|8|avx2|16000000000".to_string(),
            model: ModelConfig {
                path: "models/tiny.gguf".to_string(),
                quant: "q4_k_m".to_string(),
                size_bytes: 82_600_000,
                source: None,
            },
            load_config: LoadConfig {
                n_ctx: 2_048,
                n_batch: 512,
                n_ubatch: 128,
                n_gpu_layers: 0,
                mmap: true,
                mlock: false,
                flash_attn: true,
                cache_type_k: "q8_0".to_string(),
                cache_type_v: "q8_0".to_string(),
                numa: "local".to_string(),
                gpu_name: None,
            },
            compute_config: ComputeConfig {
                n_threads: 4,
                n_threads_batch: 4,
                cpu_affinity: None,
            },
            expected_performance: ExpectedPerformance {
                ttft_ms: 120.0,
                tpot_ms: 4.0,
                tok_s: 250.0,
                ram_peak_gb: 0.08,
                confidence: 0.5,
            },
            fallbacks: Fallbacks {
                if_ram_insufficient: Some(Box::new(RamFallback { n_ctx: 1_024 })),
            },
            ..Profile::default()
        }
    }

    #[test]
    fn default_is_versioned_and_uses_llama_cpp_defaults() {
        let profile = Profile::default();
        assert_eq!(profile.profile_version, PROFILE_VERSION);
        assert_eq!(profile.engine.name, "llama.cpp");
        assert_eq!(profile.engine.variant, "cpu");
        assert!(profile.load_config.gpu_name.is_none());
        assert_eq!(profile.device(), "cpu");
        assert_eq!(profile.load_config.n_ctx, 2_048);
        assert_eq!(profile.load_config.n_batch, 512);
        assert_eq!(profile.load_config.n_ubatch, 128);
        assert!(profile.load_config.mmap);
        assert!(profile.load_config.flash_attn);
        // Sampling is opt-in: a profile without a sampling block must not
        // force flags on the launcher.
        assert!(profile.sampling_defaults.is_none());
        let sampling = SamplingDefaults::default();
        assert_eq!(sampling.temperature, 0.8);
        assert_eq!(sampling.top_p, 0.95);
        assert_eq!(sampling.top_k, 40);
        assert_eq!(sampling.repeat_penalty, 1.1);
        assert!(profile.draft_model.is_none());
    }

    #[test]
    fn now_unix_is_a_plain_epoch_second() {
        // The M4 contract is a Unix second, not an ISO string and not millis.
        // Headroom: a live clock can only be checked against a floor.
        assert!(now_unix() > 1_600_000_000);
    }

    #[test]
    fn roundtrip_omits_an_absent_draft_model() {
        let profile = sample();
        let json = profile.to_json_string().expect("serialize profile");
        assert!(
            !json.contains("\"draft_model\""),
            "absent draft must be omitted: {json}"
        );

        let back = Profile::from_json_str(&json).expect("parse profile");
        assert_eq!(back.profile_version, PROFILE_VERSION);
        assert_eq!(back.name, profile.name);
        assert_eq!(back.created_at, profile.created_at);
        assert_eq!(back.hardware_fingerprint, profile.hardware_fingerprint);
        assert_eq!(back.engine, profile.engine);
        assert_eq!(back.model, profile.model);
        assert_eq!(back.load_config, profile.load_config);
        assert_eq!(back.compute_config, profile.compute_config);
        assert_eq!(back.fallbacks, profile.fallbacks);
        assert!(back.draft_model.is_none());
        assert_eq!(back.sampling_defaults, profile.sampling_defaults);
        // Float JSON roundtrips are compared with tolerance (AGENTS §6).
        assert!(
            (back.expected_performance.tok_s - profile.expected_performance.tok_s).abs() < 1e-9
        );
    }

    #[test]
    fn an_absent_measurement_is_omitted_and_an_old_document_parses_without_one() {
        let profile = sample();
        let json = profile.to_json_string().expect("serialize profile");
        assert!(
            !json.contains("\"measured_performance\""),
            "unmeasured profiles must omit the block: {json}"
        );

        let old = r#"{
            "profile_version": 3,
            "name": "v3-no-measurement",
            "model": { "path": "models/tiny.gguf" }
        }"#;
        let parsed = Profile::from_json_str(old).expect("old profile parses");
        assert!(parsed.measured_performance.is_none());
    }

    #[test]
    fn a_measured_block_roundtrips_without_touching_the_prediction() {
        let mut profile = sample();
        profile.measured_performance = Some(MeasuredPerformance {
            tok_s: 48.7,
            ttft_ms: 312.5,
            tpot_ms: 20.5,
            samples: 7,
            source: "chat".to_string(),
            measured_at: 1_800_000_000,
        });
        let json = profile.to_json_string().expect("serialize profile");
        assert!(json.contains("\"measured_performance\""));
        let back = Profile::from_json_str(&json).expect("parse profile");
        let measured = back.measured_performance.expect("measured block");
        assert!((measured.tok_s - 48.7).abs() < 1e-9);
        assert_eq!(measured.samples, 7);
        assert_eq!(measured.source, "chat");
        assert_eq!(measured.measured_at, 1_800_000_000);
        // The prediction is unchanged: the measurement is additive.
        assert!((back.expected_performance.tok_s - 250.0).abs() < 1e-9);
    }

    #[test]
    fn roundtrip_keeps_a_present_draft_model() {
        let mut profile = sample();
        profile.draft_model = Some(DraftConfig {
            model: "models/draft.gguf".to_string(),
            draft_k: 4,
            acceptance_rate: 0.72,
        });
        let json = profile.to_json_string().expect("serialize profile");
        assert!(
            json.contains("\"draft_model\""),
            "present draft must be serialized: {json}"
        );

        let back = Profile::from_json_str(&json).expect("parse profile");
        let draft = back.draft_model.expect("draft parsed");
        assert_eq!(draft.model, "models/draft.gguf");
        assert_eq!(draft.draft_k, 4);
        assert!((draft.acceptance_rate - 0.72).abs() < 1e-12);
    }

    #[test]
    fn roundtrips_a_v3_gpu_profile() {
        let mut profile = sample();
        profile.load_config.n_gpu_layers = 99;
        profile.load_config.gpu_name = Some("NVIDIA GeForce RTX 4050 Laptop GPU".to_string());
        profile.engine.variant = "vulkan".to_string();
        assert_eq!(profile.device(), "gpu");

        let json = profile.to_json_string().expect("serialize gpu profile");
        assert!(json.contains("\"gpu_name\""));
        assert!(json.contains("\"variant\": \"vulkan\""));
        let back = Profile::from_json_str(&json).expect("parse gpu profile");
        assert_eq!(back.engine, profile.engine);
        assert_eq!(back.load_config, profile.load_config);
        assert_eq!(back.device(), "gpu");

        // A CPU profile keeps omitting the optional GPU name.
        let cpu_json = sample().to_json_string().expect("serialize cpu profile");
        assert!(!cpu_json.contains("\"gpu_name\""));
    }

    #[test]
    fn parses_profile_with_utf8_bom() {
        let mut profile = sample();
        profile.name = "test\u{feff}profile".to_string();
        let json = profile.to_json_string().expect("serialize profile");
        let expected = Profile::from_json_str(&json).expect("parse profile");

        for prefix in ["\u{feff}", "\u{feff}\r\n"] {
            let parsed =
                Profile::from_json_str(&format!("{prefix}{json}")).expect("parse profile with BOM");
            assert_eq!(parsed, expected);
            assert_eq!(parsed.name, profile.name);
        }
    }

    #[test]
    fn rejects_invalid_json_with_bom() {
        for json in ["\u{feff}", "\u{feff}{", "\u{feff}\u{feff}{}", " \u{feff}{}"] {
            assert!(Profile::from_json_str(json).is_err(), "accepted {json:?}");
        }
    }

    #[test]
    fn missing_fields_use_defaults_for_forward_compat() {
        let json = r#"{
            "profile_version": 1,
            "name": "partial",
            "model": { "path": "models/tiny.gguf" }
        }"#;
        let profile = Profile::from_json_str(json).expect("parse partial profile");
        assert_eq!(profile.name, "partial");
        assert_eq!(profile.model.quant, "q4_k_m");
        assert_eq!(profile.load_config.n_ctx, 2_048);
        assert!(profile.sampling_defaults.is_none());
        assert!(profile.draft_model.is_none());
    }
}

#[cfg(test)]
mod error_display_tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn json_error_keeps_cause_in_source_only() {
        let err = Profile::from_json_str("{oops").unwrap_err();
        assert_eq!(err.to_string(), "invalid profile JSON");
        assert!(err.source().is_some());
    }

    #[test]
    fn v2_roundtrips_source() {
        let mut profile = Profile::default();
        profile.model.source = Some(ModelSource {
            repo: "Qwen/Qwen3-8B-GGUF".to_string(),
            file: "Qwen3-8B-Q4_K_M.gguf".to_string(),
            revision: "7c41481f".to_string(),
            sha256: "d".repeat(64),
            size: 5_027_783_488,
        });
        let back = Profile::from_json_str(&profile.to_json_string().expect("ser")).expect("de");
        assert_eq!(back.model.source, profile.model.source);
        // Profiles without a source keep omitting the key.
        let plain = Profile::default().to_json_string().expect("ser");
        assert!(!plain.contains("\"source\""));
    }

    #[test]
    fn display_path_uses_forward_slashes_on_windows() {
        let path = std::path::Path::new("models/x.gguf");
        assert_eq!(display_path(path), "models/x.gguf");
        #[cfg(windows)]
        assert_eq!(
            display_path(std::path::Path::new(r"C:\models\x.gguf")),
            "C:/models/x.gguf"
        );
    }

    #[test]
    fn expand_home_only_touches_the_attune_prefix() {
        let home = std::path::Path::new("/home/u/.attune");
        assert_eq!(
            expand_home("~/.attune/models/a/b.gguf", home),
            home.join("models/a/b.gguf")
        );
        assert_eq!(
            expand_home("F:/x.gguf", home),
            std::path::PathBuf::from("F:/x.gguf")
        );
    }
}
