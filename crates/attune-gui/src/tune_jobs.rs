//! Background operations for the Tune and Profiles views.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use attune_bench::bandwidth::{read_bandwidth, BandwidthConfig};
use attune_bench::e2e::{DEFAULT_GEN_TOKENS, DEFAULT_PROMPT_TOKENS};
use attune_estimate::model::registry::CatalogModel;
use attune_estimate::{
    default_compute_buffer_bytes, gpu_bandwidth_gbps, host_resident_bytes, kv_bytes_per_token,
    max_gpu_layers, moe_active_params_for_arch, probe_gguf_file, vram_needed_bytes, HwInputs,
    Quant, GPU_DECODE_EFFICIENCY,
};
use attune_hal::{cpu::theoretical_fp32_gflops, HardwareInfo};
use attune_profile::{migrate_value, ModelSource, Profile};
use attune_tune::export::hardware_fingerprint_with_gpu;
use attune_tune::{
    expand_full_grid_with_quants, from_best, grow_context, prune, rank_by_estimate,
    run_verify_topk, select_configs, Device, GpuTarget, Objective, ProfileInputs, RankedConfig,
    ThreadShape, TuneModel, CHAT_CTX_CAP, GPU_PREFILL_TFLOPS,
};

const MAX_CONFIGS: usize = 64;

#[derive(Clone)]
pub struct ModelInput {
    pub label: String,
    pub quant_label: String,
    quant: Quant,
    model: TuneModel,
    context_limit: Option<u32>,
    profile_path: String,
    download: Option<ModelSource>,
    local_path: Option<PathBuf>,
    warnings: Vec<String>,
}

impl ModelInput {
    pub fn catalog(model: &CatalogModel, quant: Quant) -> Result<Self, String> {
        let file = model.file_for(quant).ok_or_else(|| {
            let available = model
                .files
                .iter()
                .map(|file| file.quant.as_str())
                .collect::<Vec<_>>();
            format!("{} offers {}.", model.display, available.join(", "))
        })?;
        let download = ModelSource {
            repo: file.repo.clone(),
            file: file.file.clone(),
            revision: file.revision.clone(),
            sha256: file.sha256.clone(),
            size: file.size,
        };
        let arch = model.arch.to_arch();
        let profile_path = download.home_path();
        let local_path = attune_fetch::home_dir()
            .ok()
            .map(|home| attune_profile::expand_home(&profile_path, &home))
            .filter(|path| path.is_file());
        Ok(Self {
            label: model.id.clone(),
            quant_label: quant.as_str().to_string(),
            quant,
            model: TuneModel {
                params: model.params,
                active_params: model
                    .active_params
                    .or_else(|| moe_active_params_for_arch(&arch, model.params)),
                weight_bytes: Some(file.size),
                kv_f16_per_token: kv_bytes_per_token(&arch),
                n_layers: Some(arch.n_layer),
                thread_shape: None,
            },
            context_limit: Some(model.ctx_default),
            profile_path,
            download: Some(download),
            local_path,
            warnings: Vec::new(),
        })
    }

    pub fn local(path: &Path) -> Result<Self, String> {
        let path = fs::canonicalize(path).map_err(|err| err.to_string())?;
        let probe = probe_gguf_file(&path).map_err(|err| err.to_string())?;
        let weight_bytes = fs::metadata(&path).map_err(|err| err.to_string())?.len();
        let profile_path = path
            .to_str()
            .ok_or("This GGUF path cannot be stored in a JSON profile.")?;
        // Values from llama.cpp's llama_ftype enum in include/llama.h.
        let quant_label = match probe.facts.file_type {
            Some(0) => "fp32".to_string(),
            Some(1) => "fp16".to_string(),
            Some(2) => "q4_0".to_string(),
            Some(3) => "q4_1".to_string(),
            Some(7) => "q8_0".to_string(),
            Some(10) => "q2_k".to_string(),
            Some(12) => "q3_k_m".to_string(),
            Some(14) => "q4_k_s".to_string(),
            Some(15) => "q4_k_m".to_string(),
            Some(17) => "q5_k_m".to_string(),
            Some(18) => "q6_k".to_string(),
            Some(32) => "bf16".to_string(),
            Some(1024) | None => "unknown".to_string(),
            Some(value) => format!("file type {value}"),
        };
        let arch = probe.arch.as_ref();
        let quantified = quant_label.parse::<Quant>();
        let mut warnings = probe.warning.iter().cloned().collect::<Vec<_>>();
        if arch.is_none() {
            warnings.push("KV cache excluded because the GGUF has no attention shape.".to_string());
        }
        if quantified.is_err() {
            warnings.push(format!(
                "Using the F16 compute estimate for GGUF quant {quant_label}."
            ));
        }
        Ok(Self {
            label: path
                .file_stem()
                .unwrap_or(path.as_os_str())
                .to_string_lossy()
                .into_owned(),
            quant: quantified.unwrap_or(Quant::Fp16),
            quant_label,
            model: TuneModel {
                params: probe
                    .params()
                    .ok_or("The GGUF has no usable parameter count.")?,
                active_params: probe.active_params(),
                weight_bytes: Some(weight_bytes),
                kv_f16_per_token: arch.map_or(0.0, kv_bytes_per_token),
                n_layers: arch.map(|arch| arch.n_layer),
                thread_shape: None,
            },
            context_limit: probe.facts.context_length,
            profile_path: profile_path.to_string(),
            download: None,
            local_path: Some(path),
            warnings,
        })
    }
}

#[derive(Default)]
pub struct Overrides {
    pub context: Option<u32>,
    pub threads: Option<u32>,
    pub batch: Option<u32>,
    pub kv: Option<Quant>,
    pub layers: Option<u32>,
}

#[derive(Clone)]
pub struct Ranking {
    pub configs: Vec<RankedConfig>,
    pub warnings: Vec<String>,
    model: ModelInput,
    hardware: HardwareInfo,
    gpu: Option<(GpuTarget, u64)>,
    objective: Objective,
    llama_cli: Option<PathBuf>,
    engine_version: Option<String>,
}

pub fn estimate(
    mut model: ModelInput,
    objective: Objective,
    device: Device,
    options: Overrides,
    bandwidth: Option<f64>,
) -> Result<Ranking, String> {
    let hardware = HardwareInfo::detect().map_err(|err| err.to_string())?;
    let bandwidth = match bandwidth.filter(|value| value.is_finite() && *value > 0.0) {
        Some(value) => value,
        None => {
            read_bandwidth(&BandwidthConfig::from_hardware(&hardware))
                .map_err(|err| err.to_string())?
                .read_gbps
        }
    };
    let cores = hardware.cpu.physical_cores.max(1);
    model.model.thread_shape = Some(ThreadShape::new(cores, hardware.cpu.logical_cores));
    let gflops = if hardware.cpu.theoretical_fp32_gflops > 0.0 {
        hardware.cpu.theoretical_fp32_gflops
    } else {
        theoretical_fp32_gflops(cores, &hardware.cpu.simd_flags, 3.0)
    };
    let gpu = if device == Device::Cpu {
        None
    } else {
        hardware.gpu.devices.iter().find_map(|adapter| {
            let vram = adapter.vram_free_bytes.filter(|bytes| *bytes > 0)?;
            let bandwidth = gpu_bandwidth_gbps(&adapter.name)?;
            Some((
                GpuTarget {
                    name: adapter.name.clone(),
                    vram_free_bytes: vram,
                    vram_gbps: bandwidth * GPU_DECODE_EFFICIENCY,
                    prefill_tflops: GPU_PREFILL_TFLOPS,
                    compute_buffer_bytes: None,
                },
                adapter.vram_total_bytes.unwrap_or(vram),
            ))
        })
    };
    let target = gpu.as_ref().map(|(target, _)| target);
    let mut warnings = model.warnings.clone();
    if device == Device::Auto && target.is_none() {
        warnings.push(
            "No GPU with known available VRAM and bandwidth. Ranked CPU configurations."
                .to_string(),
        );
    }
    if options
        .context
        .zip(model.context_limit)
        .is_some_and(|(ctx, limit)| ctx > limit)
    {
        return Err(format!(
            "Context exceeds the model limit of {} tokens.",
            model.context_limit.unwrap_or_default()
        ));
    }
    let (mut grid, _) = expand_full_grid_with_quants(cores, &[model.quant]);
    let limit = model.context_limit.unwrap_or(u32::MAX);
    for config in &mut grid {
        // Build from the same constructor as the tuner so changing KV also updates K/V types.
        *config = attune_tune::TuneConfig::new(
            config.quant,
            options.context.unwrap_or(config.n_ctx.min(limit)),
            options.threads.unwrap_or(config.n_threads),
            options.batch.unwrap_or(config.n_batch),
            options.kv.unwrap_or(config.cache_kv),
        );
    }
    let mut unique = Vec::new();
    for config in grid {
        if !unique.contains(&config) {
            unique.push(config);
        }
    }
    let mut configs = if let Some(layers) = options.layers {
        match (device, layers, target) {
            (Device::Gpu, 0, _) | (Device::Cpu, 1.., _) => {
                return Err("GPU layers conflict with the selected device.".to_string());
            }
            (_, 0, _) => unique,
            (_, _, Some(target)) => {
                let total = model
                    .model
                    .n_layers
                    .ok_or("GPU tuning needs the model layer count.")?;
                unique
                    .into_iter()
                    .filter_map(|mut config| {
                        let fit = max_gpu_layers(
                            model.model.weight_bytes_for(config.quant),
                            total,
                            model.model.kv_per_token(config.cache_kv) * f64::from(config.n_ctx),
                            default_compute_buffer_bytes(config.n_ctx),
                            target.vram_free_bytes,
                        );
                        if layers > fit {
                            return None;
                        }
                        config.n_gpu_layers = layers;
                        Some(config)
                    })
                    .collect()
            }
            _ => return Err("GPU layers require a GPU with known VRAM and bandwidth.".to_string()),
        }
    } else {
        select_configs(device, unique, &model.model, target, cores)
            .map_err(|err| err.to_string())?
    };
    if let Some(threads) = options.threads {
        for config in &mut configs {
            config.n_threads = threads;
        }
    }
    let available = hardware.memory.available_bytes as f64;
    let prompt = DEFAULT_PROMPT_TOKENS as u64;
    let generation = u64::from(DEFAULT_GEN_TOKENS);
    let (kept, _) = prune(
        &configs,
        &model.model,
        available,
        prompt,
        generation,
        cores,
        MAX_CONFIGS,
    );
    if kept.is_empty() {
        return Err(
            "No candidate fits the available memory and settings. Try a smaller context or quant."
                .to_string(),
        );
    }
    let ranked = rank_by_estimate(
        &kept,
        &model.model,
        target,
        HwInputs {
            bw_gbps: bandwidth,
            flops_gflops: gflops,
            int8_gops: None,
        },
        available,
        objective,
        prompt,
        generation,
    )
    .map_err(|err| err.to_string())?;
    let llama_cli = model
        .local_path
        .as_ref()
        .filter(|_| ranked.iter().any(|entry| entry.device == Device::Cpu))
        .and_then(|_| resolve_cpu_verify_cli());
    Ok(Ranking {
        configs: ranked,
        warnings,
        model,
        hardware,
        gpu,
        objective,
        llama_cli,
        engine_version: None,
    })
}

impl Ranking {
    pub fn can_verify(&self) -> bool {
        self.llama_cli.is_some()
            && self
                .configs
                .iter()
                .any(|entry| entry.device == Device::Cpu && !entry.verified)
    }

    pub fn verify(mut self) -> Result<Self, String> {
        let path = self
            .model
            .local_path
            .as_deref()
            .ok_or("Select a local GGUF first.")?;
        let cli = self
            .llama_cli
            .as_deref()
            .and_then(Path::to_str)
            .ok_or("llama-cli is unavailable.")?;
        let outcome = run_verify_topk(
            &self.configs,
            self.objective,
            2,
            path,
            Some(cli),
            DEFAULT_PROMPT_TOKENS,
            DEFAULT_GEN_TOKENS,
            None,
        )
        .map_err(|err| err.to_string())?;
        self.configs = outcome.configs;
        self.warnings.extend(outcome.warnings);
        self.engine_version = outcome.engine_version;
        Ok(self)
    }

    pub fn default_file_name(&self) -> String {
        let label = self
            .model
            .label
            .replace(['/', '\\', ':', '*', '?', '"', '<', '>', '|'], "-");
        format!("{label}-{}.json", self.objective)
    }

    pub fn ram_bytes(&self, entry: &RankedConfig) -> f64 {
        let config = &entry.config;
        host_resident_bytes(
            self.model.model.weight_bytes_for(config.quant),
            self.model.model.n_layers.unwrap_or_default(),
            config.n_gpu_layers,
            self.model.model.kv_per_token(config.cache_kv) * f64::from(config.n_ctx),
        )
    }

    pub fn vram_bytes(&self, entry: &RankedConfig) -> Option<f64> {
        let config = &entry.config;
        let layers = self
            .model
            .model
            .n_layers
            .filter(|_| config.n_gpu_layers > 0)?;
        Some(vram_needed_bytes(
            self.model.model.weight_bytes_for(config.quant),
            layers,
            config.n_gpu_layers,
            self.model.model.kv_per_token(config.cache_kv) * f64::from(config.n_ctx),
            default_compute_buffer_bytes(config.n_ctx),
        ))
    }

    pub fn profile(&self, index: usize, name: &str) -> Option<Profile> {
        let entry = self.configs.get(index)?;
        let gpu = self.gpu.as_ref().filter(|_| entry.device == Device::Gpu);
        let cpu = &self.hardware.cpu;
        let fingerprint = hardware_fingerprint_with_gpu(
            &cpu.brand,
            cpu.physical_cores,
            &cpu.simd,
            self.hardware.memory.total_bytes,
            gpu.map(|(gpu, bytes)| (gpu.name.as_str(), *bytes)),
        );
        // Tune ranks with a small window; grow it to what the fixed choices
        // can hold before the profile is written (chat-context design, Part 1).
        let mut config = entry.config.clone();
        config.n_ctx = grow_context(
            &entry.config,
            &self.model.model,
            gpu.map(|(gpu, _)| gpu),
            self.hardware.memory.available_bytes as f64,
            self.model.context_limit.unwrap_or(CHAT_CTX_CAP),
        );
        let ram_peak_gb = host_resident_bytes(
            self.model.model.weight_bytes_for(config.quant),
            self.model.model.n_layers.unwrap_or_default(),
            config.n_gpu_layers,
            self.model.model.kv_per_token(config.cache_kv) * f64::from(config.n_ctx),
        ) / 1e9;
        let mut profile = from_best(
            &config,
            entry.decode_tps,
            entry.ttft_ms,
            &ProfileInputs {
                name,
                fingerprint: &fingerprint,
                engine_version: self
                    .engine_version
                    .as_deref()
                    .filter(|_| entry.verified)
                    .unwrap_or("unknown (estimate-only)"),
                model_path: &self.model.profile_path,
                quant: config.quant,
                size_bytes: self.model.model.weight_bytes_for(config.quant).round() as u64,
                ram_peak_gb,
                confidence: 0.5,
                source: self.model.download.clone(),
            },
        );
        profile.model.quant.clone_from(&self.model.quant_label);
        if let Some((gpu, _)) = gpu {
            profile.load_config.gpu_name = Some(gpu.name.clone());
            profile.engine.variant = attune_fetch::home_dir()
                .ok()
                .and_then(|home| attune_fetch::find_installed_gpu(&home, "llama-server"))
                .map_or("auto", |(variant, _)| variant)
                .to_string();
        }
        Some(profile)
    }
}

fn resolve_cpu_verify_cli() -> Option<PathBuf> {
    use attune_bench::llama::{resolve_llama_cli, ENV_LLAMA_CLI};

    if std::env::var(ENV_LLAMA_CLI).is_ok_and(|value| !value.trim().is_empty()) {
        return resolve_llama_cli(None).ok();
    }
    let home = attune_fetch::home_dir().ok();
    home.as_deref()
        .and_then(|home| attune_fetch::find_installed(home, "llama-cli"))
        .or_else(|| resolve_llama_cli(None).ok())
        .or_else(|| {
            attune_fetch::find_installed_gpu(home.as_deref()?, "llama-cli").map(|(_, path)| path)
        })
}

#[derive(Clone)]
pub struct SavedProfile {
    pub path: PathBuf,
    pub profile: Profile,
}

impl SavedProfile {
    pub fn read(path: PathBuf) -> Result<Self, String> {
        let path = fs::canonicalize(path).map_err(|err| err.to_string())?;
        let text = fs::read_to_string(&path).map_err(|err| err.to_string())?;
        let value: serde_json::Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
            .map_err(|err| err.to_string())?;
        if !value.get("model").is_some_and(serde_json::Value::is_object) {
            return Err("This JSON does not contain an Attune model profile.".to_string());
        }
        let mut profile = migrate_value(value);
        if profile.model.path.trim().is_empty() {
            return Err("The profile has no model path.".to_string());
        }
        if profile.name.trim().is_empty() {
            profile.name = path.file_stem().map_or_else(
                || "Attune profile".to_string(),
                |name| name.to_string_lossy().into_owned(),
            );
        }
        Ok(Self { path, profile })
    }

    pub fn write(path: PathBuf, profile: Profile) -> Result<Self, String> {
        static SAVE_NUMBER: AtomicU64 = AtomicU64::new(0);
        let json = profile.to_json_string().map_err(|err| err.to_string())?;
        let temp = path.with_file_name(format!(
            ".attune-{}-{}.tmp",
            std::process::id(),
            SAVE_NUMBER.fetch_add(1, Ordering::Relaxed),
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|err| err.to_string())?;
        let written = file
            .write_all(json.as_bytes())
            .and_then(|_| file.sync_all());
        drop(file);
        if let Err(err) = written.and_then(|_| fs::rename(&temp, &path)) {
            let _ = fs::remove_file(&temp);
            return Err(err.to_string());
        }
        Self::read(path)
    }
}

pub fn list_profiles() -> Result<(PathBuf, Vec<SavedProfile>), String> {
    let directory = attune_serve::profiles_dir().map_err(|err| err.to_string())?;
    let directory = fs::canonicalize(directory).map_err(|err| err.to_string())?;
    let profiles = fs::read_dir(&directory)
        .map_err(|err| err.to_string())?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .filter_map(|path| SavedProfile::read(path).ok())
        .collect::<Vec<_>>();
    Ok((directory, profiles))
}
