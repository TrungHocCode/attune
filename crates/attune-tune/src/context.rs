//! Grow the winning config's context window to what the hardware can hold.
//!
//! Ranking picks the speed knobs (quant, threads, batch, KV format and GPU
//! layer count) with a small `n_ctx` because the context axis only tried
//! `{2048, 4096}`. A larger window costs memory, not decode speed: decode
//! streams the tokens actually in the cache, not the allocated window. This
//! module therefore chooses `n_ctx` **after** ranking, from the memory left by
//! the fixed knobs, and never changes any of them (not even `n_gpu_layers`).

use attune_estimate::{compute_buffer_bytes, max_gpu_layers, offload_layers};

use crate::sweep::{GpuTarget, TuneModel};
use crate::TuneConfig;

/// Largest context window tune will ever plan for chat, regardless of the
/// model's documented maximum. 32K keeps the KV cache inside a 6 GB laptop GPU
/// and matches the chat-context design's `CHAT_CTX_CAP`.
pub const CHAT_CTX_CAP: u32 = 32_768;

/// Windows tried in ascending order, stopping at the largest that fits.
const CANDIDATES: [u32; 4] = [4_096, 8_192, 16_384, 32_768];

/// RAM kept free at serve time: the larger of 1 GiB and 15% of the free
/// memory. The user's desktop and the HTTP proxy also live in RAM; a profile
/// that sits exactly on the edge OOMs as soon as anything else starts.
const RAM_HEADROOM_FRACTION: f64 = 0.15;
const RAM_HEADROOM_FLOOR_BYTES: f64 = 1024.0 * 1024.0 * 1024.0;

/// Choose the largest context window the fixed configuration can hold.
///
/// `config` is the ranked winner; only its `n_ctx` is considered, every other
/// choice stays fixed. The result is never smaller than `config.n_ctx` and
/// never larger than `min(ctx_max, CHAT_CTX_CAP)`.
///
/// * **GPU configs** (`n_gpu_layers > 0`): the same layer count must still fit
///   in free VRAM under the rules [`crate::gpu_configs`] uses
///   ([`max_gpu_layers`], [`compute_buffer_bytes`] and the VRAM safety margin).
///   The layer count is never lowered to make room.
/// * **CPU configs**: weights + KV(`n_ctx`) + compute buffer must stay inside
///   `ram_free_bytes` after the headroom above.
///
/// `ram_free_bytes` is the live available RAM; a non-positive or non-finite
/// value means "unknown" and the window stays at `config.n_ctx`. A model whose
/// KV shape is unknown is treated the same way because its cache cannot be
/// sized honestly.
pub fn grow_context(
    config: &TuneConfig,
    model: &TuneModel,
    gpu: Option<&GpuTarget>,
    ram_free_bytes: f64,
    ctx_max: u32,
) -> u32 {
    let limit = ctx_max.min(CHAT_CTX_CAP);
    let mut chosen = config.n_ctx;
    for candidate in CANDIDATES {
        if candidate > limit || candidate <= chosen {
            continue;
        }
        if candidate_fits(config, model, gpu, ram_free_bytes, candidate) {
            chosen = candidate;
        }
    }
    chosen
}

/// Whether `n_ctx` tokens fit for the config's fixed choices.
fn candidate_fits(
    config: &TuneConfig,
    model: &TuneModel,
    gpu: Option<&GpuTarget>,
    ram_free_bytes: f64,
    n_ctx: u32,
) -> bool {
    let kv_per_token = model.kv_per_token(config.cache_kv);
    if !kv_per_token.is_finite() || kv_per_token <= 0.0 {
        return false;
    }
    let kv_bytes = kv_per_token * f64::from(n_ctx);
    let weight_bytes = model.weight_bytes_for(config.quant);

    if config.n_gpu_layers > 0 {
        let Some(gpu) = gpu else {
            return false;
        };
        let Some(n_layers) = model.n_layers.filter(|&layers| layers > 0) else {
            return false;
        };
        let compute = compute_buffer_bytes(n_ctx, gpu.compute_buffer_bytes);
        if max_gpu_layers(
            weight_bytes,
            n_layers,
            kv_bytes,
            compute,
            gpu.vram_free_bytes,
        ) < config.n_gpu_layers
        {
            return false;
        }
        // A split config runs only some layers on the GPU; the rest stream
        // from system RAM, so the CPU-resident share must fit there too. A
        // full offload keeps only the VRAM check above.
        let offloadable = offload_layers(n_layers);
        if offloadable == 0 {
            return false;
        }
        let frac = f64::from(config.n_gpu_layers.min(offloadable)) / f64::from(offloadable);
        if frac >= 1.0 {
            return true;
        }
        let Some(budget) = ram_budget(ram_free_bytes) else {
            return false;
        };
        let cpu_needed = (1.0 - frac) * (weight_bytes + kv_bytes);
        return cpu_needed.is_finite() && cpu_needed <= budget;
    }

    let Some(budget) = ram_budget(ram_free_bytes) else {
        return false;
    };
    let needed = weight_bytes + kv_bytes + compute_buffer_bytes(n_ctx, None);
    needed.is_finite() && needed <= budget
}

/// Free RAM a grown window may use: `ram_free_bytes` minus the headroom kept
/// for the desktop and the proxy. `None` when RAM is unknown, which callers
/// treat as "does not fit" rather than growing blind.
fn ram_budget(ram_free_bytes: f64) -> Option<f64> {
    if !ram_free_bytes.is_finite() || ram_free_bytes <= 0.0 {
        return None;
    }
    let headroom = (ram_free_bytes * RAM_HEADROOM_FRACTION).max(RAM_HEADROOM_FLOOR_BYTES);
    let budget = ram_free_bytes - headroom;
    (budget > 0.0).then_some(budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use attune_estimate::{default_compute_buffer_bytes, Quant};

    /// Qwen3-4B-Instruct-2507 Q4_K_M as the catalog pins it: 36 blocks, 8 KV
    /// heads of 128, a 2,497,280,480-byte file and a 256K documented window.
    fn qwen3_4b() -> TuneModel {
        TuneModel {
            params: 4_022_468_096,
            active_params: None,
            weight_bytes: Some(2_497_280_480),
            kv_f16_per_token: 147_456.0,
            n_layers: Some(36),
            thread_shape: None,
        }
    }

    fn full_offload() -> TuneConfig {
        TuneConfig {
            // 36 blocks plus the output layer, as llama.cpp can offload it.
            n_gpu_layers: 37,
            ..TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16)
        }
    }

    /// A 14B-class model that cannot fully offload to 6 GB: 9 GB of Q4_K_M
    /// weights, 48 blocks and a 196,608-byte KV cache per token.
    fn qwen14b_split() -> TuneModel {
        TuneModel {
            params: 14_700_000_000,
            active_params: None,
            weight_bytes: Some(9_000_000_000),
            kv_f16_per_token: 196_608.0,
            n_layers: Some(48),
            thread_shape: None,
        }
    }

    fn rtx_4050(free_bytes: u64) -> GpuTarget {
        GpuTarget {
            name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
            vram_free_bytes: free_bytes,
            vram_gbps: 163.2,
            prefill_tflops: 15.0,
            compute_buffer_bytes: None,
        }
    }

    /// Largest window the GPU formula allows for this exact config.
    fn formula_max(model: &TuneModel, config: &TuneConfig, gpu: &GpuTarget, limit: u32) -> u32 {
        CANDIDATES
            .into_iter()
            .filter(|&ctx| ctx <= limit)
            .filter(|&ctx| {
                max_gpu_layers(
                    model.weight_bytes_for(config.quant),
                    model.n_layers.expect("layers"),
                    model.kv_per_token(config.cache_kv) * f64::from(ctx),
                    default_compute_buffer_bytes(ctx),
                    gpu.vram_free_bytes,
                ) >= config.n_gpu_layers
            })
            .max()
            .unwrap_or(config.n_ctx)
    }

    #[test]
    fn full_offload_on_a_6gb_gpu_grows_to_16384() {
        let model = qwen3_4b();
        let config = full_offload();
        // 6 GiB of free VRAM: 16K fits, 32K does not.
        let gpu = rtx_4050(6 * 1024 * 1024 * 1024);

        let chosen = grow_context(&config, &model, Some(&gpu), 0.0, 262_144);

        assert_eq!(chosen, 16_384);
        assert_eq!(chosen, formula_max(&model, &config, &gpu, CHAT_CTX_CAP));
        // Every larger candidate is over budget, so the formula is the reason.
        assert!(
            max_gpu_layers(
                model.weight_bytes_for(config.quant),
                model.n_layers.expect("layers"),
                model.kv_per_token(config.cache_kv) * f64::from(32_768),
                default_compute_buffer_bytes(32_768),
                gpu.vram_free_bytes,
            ) < config.n_gpu_layers
        );
    }

    #[test]
    fn it_never_lowers_the_gpu_layer_count() {
        let model = qwen3_4b();
        // A full offload with only 3 GiB free: not even the ranked 2048 window
        // fits at 37 layers, so the window stays put instead of dropping layers.
        let config = full_offload();
        let gpu = rtx_4050(3 * 1024 * 1024 * 1024);

        let chosen = grow_context(&config, &model, Some(&gpu), 0.0, 262_144);

        assert_eq!(chosen, config.n_ctx);
        assert_eq!(config.n_gpu_layers, 37);
        // The reported window still plans the same (unchanged) layer count.
        assert!(
            max_gpu_layers(
                model.weight_bytes_for(config.quant),
                model.n_layers.expect("layers"),
                model.kv_per_token(config.cache_kv) * f64::from(chosen),
                default_compute_buffer_bytes(chosen),
                gpu.vram_free_bytes,
            ) < config.n_gpu_layers,
            "the test GPU is deliberately too small for 37 layers"
        );
    }

    #[test]
    fn a_split_gpu_config_also_needs_its_cpu_share_in_ram() {
        let model = qwen14b_split();
        // 28 of 49 offloadable layers: the rest stream from system RAM.
        let config = TuneConfig {
            n_gpu_layers: 28,
            ..TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16)
        };
        let gpu = rtx_4050(6 * 1024 * 1024 * 1024);

        // VRAM alone would allow the 4096 window at this layer count.
        assert!(
            max_gpu_layers(
                model.weight_bytes_for(config.quant),
                model.n_layers.expect("layers"),
                model.kv_per_token(config.cache_kv) * 4_096.0,
                default_compute_buffer_bytes(4_096),
                gpu.vram_free_bytes,
            ) >= config.n_gpu_layers
        );

        // 3 GB of RAM cannot hold the 21/49 CPU share, so the window stays.
        assert_eq!(
            grow_context(&config, &model, Some(&gpu), 3_000_000_000.0, 32_768),
            2_048
        );
        // 32 GB can, so the same split config grows.
        assert_eq!(
            grow_context(&config, &model, Some(&gpu), 32_000_000_000.0, 32_768),
            4_096
        );
    }

    #[test]
    fn cpu_with_2gb_free_keeps_the_input_window() {
        let mut model = qwen3_4b();
        // Weights alone are larger than the 2 GB budget after headroom.
        let config = TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16);

        let chosen = grow_context(&config, &model, None, 2_000_000_000.0, 262_144);

        assert_eq!(chosen, 2_048);

        // With plenty of RAM the same CPU config does grow, so the test above
        // is about the budget, not a CPU-only short circuit.
        model.weight_bytes = Some(2_497_280_480);
        let chosen = grow_context(&config, &model, None, 96_000_000_000.0, 262_144);
        assert_eq!(chosen, CHAT_CTX_CAP);
    }

    #[test]
    fn it_caps_at_ctx_max_even_with_unlimited_memory() {
        let model = qwen3_4b();
        let config = TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16);

        // The model only documents 8K: never plan beyond it.
        assert_eq!(grow_context(&config, &model, None, 1e15, 8_192), 8_192);
        // Models that document 256K still stop at the chat cap.
        assert_eq!(
            grow_context(&config, &model, None, 1e15, 262_144),
            CHAT_CTX_CAP
        );
        // An unknown max falls back to the cap too.
        assert_eq!(
            grow_context(&config, &model, None, 1e15, u32::MAX),
            CHAT_CTX_CAP
        );
    }

    #[test]
    fn unknown_kv_or_ram_never_grows_the_window() {
        let config = TuneConfig::new(Quant::Q4_K_M, 2_048, 8, 512, Quant::Fp16);
        let no_kv = TuneModel {
            kv_f16_per_token: 0.0,
            ..qwen3_4b()
        };
        assert_eq!(grow_context(&config, &no_kv, None, 1e15, 262_144), 2_048);

        let model = qwen3_4b();
        assert_eq!(grow_context(&config, &model, None, 0.0, 262_144), 2_048);
        assert_eq!(
            grow_context(&config, &model, None, f64::NAN, 262_144),
            2_048
        );
    }
}
