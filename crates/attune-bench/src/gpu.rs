//! GPU device discovery and the measured-VRAM-bandwidth block (M7 slice 3B).
//!
//! llama.cpp builds with a GPU backend can list their devices
//! (`llama-cli --list-devices`). The output is a handful of lines such as
//!
//! ```text
//!   Vulkan0: Intel(R) Graphics (RPL-P) (5934 MiB, 5150 MiB free)
//!   Vulkan1: NVIDIA GeForce RTX 4050 Laptop GPU (5921 MiB, 5153 MiB free)
//! ```
//!
//! The device id (`Vulkan1`) is what `-dev` expects, so [`pick_device`] picks
//! one deliberately instead of letting llama.cpp default to Vulkan0 (which on
//! a laptop can be the integrated GPU listed first).
//!
//! Everything that reads text is pure ([`parse_list_devices`],
//! [`pick_device`]) and unit-tested against canned output; only
//! [`list_devices`] spawns a process, reusing the bounded runner in
//! [`crate::llama`].

use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::e2e::E2eResult;
use crate::llama::{run_once, stderr_tail};
use crate::BenchError;

/// Deadline for `--list-devices`. The probe only enumerates adapters, so a
/// healthy build answers in well under a second.
pub const LIST_DEVICES_TIMEOUT: Duration = Duration::from_secs(10);

/// Deadline for the direct `llama-bench -p` prefill run. It loads the model
/// once and runs a few repetitions of a 512-token prompt, so a few minutes is
/// generous even on a laptop dGPU.
pub const LLAMA_BENCH_TIMEOUT: Duration = Duration::from_secs(300);

/// One device as listed by llama.cpp: `(id, name, total MiB)`.
///
/// `id` is the `-dev` value (`Vulkan0`, `CUDA1`, …). `total` is the total
/// memory in MiB when the build reports it; `None` when the parenthesis is
/// absent or unparseable.
pub type DeviceEntry = (String, String, Option<u64>);

/// Parse `llama.cpp --list-devices` output into `(id, name, total MiB)`.
///
/// Unrecognised lines (headers, empty lines, chatter) are ignored rather than
/// failing the parse. The total is the *first* `N MiB` value inside the
/// trailing parenthesis; the free value that follows it is ignored.
pub fn parse_list_devices(text: &str) -> Vec<DeviceEntry> {
    let mut out = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let Some((id, rest)) = line.split_once(':') else {
            continue;
        };
        let id = id.trim();
        if !is_device_id(id) {
            continue;
        }
        let rest = rest.trim();
        if rest.is_empty() {
            continue;
        }
        let (name, params) = match rest.rfind('(') {
            Some(idx) => (rest[..idx].trim(), Some(&rest[idx + 1..])),
            None => (rest, None),
        };
        if name.is_empty() {
            continue;
        }
        out.push((
            id.to_string(),
            name.to_string(),
            params.and_then(parse_total_mib),
        ));
    }
    out
}

/// A device id is one token of ASCII alphanumerics that starts with a letter:
/// `Vulkan1`, `CUDA0`, `Metal`, `BLAS`. That rejects `Available devices:` and
/// log prefixes like `ggml_vulkan:` without a hard-coded list of backends.
fn is_device_id(id: &str) -> bool {
    let mut chars = id.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric())
}

/// First `N MiB` value in a parenthesis body, e.g. `5921 MiB, 5153 MiB free`.
fn parse_total_mib(params: &str) -> Option<u64> {
    let fields: Vec<&str> = params.split_whitespace().collect();
    for pair in fields.windows(2) {
        if pair[1].trim_end_matches(',') != "MiB" {
            continue;
        }
        if let Ok(mib) = pair[0].trim_end_matches(',').parse::<u64>() {
            return Some(mib);
        }
    }
    None
}

/// True for adapters we do not want to run a bench on when a discrete GPU is
/// present: Intel graphics and anything labelled integrated.
fn is_integrated(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("intel")
        || lower.contains("integrated")
        || lower.contains("uhd graphics")
        || lower.contains("iris")
        || lower.contains("radeon graphics")
}

/// Pick the device id to pass to `-dev`.
///
/// A `preferred_name` (the NVIDIA/AMD adapter from `attune detect`) wins when
/// some listed name contains it (case-insensitive). Otherwise the discrete
/// adapter with the most reported memory wins, skipping Intel/integrated
/// devices; if every listed device is integrated, the largest is still used
/// rather than returning nothing.
pub fn pick_device(devices: &[DeviceEntry], preferred_name: Option<&str>) -> Option<String> {
    if let Some(preferred) = preferred_name.map(str::trim).filter(|s| !s.is_empty()) {
        let needle = preferred.to_ascii_lowercase();
        if let Some((id, _, _)) = devices
            .iter()
            .find(|(_, name, _)| name.to_ascii_lowercase().contains(&needle))
        {
            return Some(id.clone());
        }
    }

    let discrete: Vec<&DeviceEntry> = devices
        .iter()
        .filter(|(_, name, _)| !is_integrated(name))
        .collect();
    let pool: Vec<&DeviceEntry> = if discrete.is_empty() {
        devices.iter().collect()
    } else {
        discrete
    };
    pool.into_iter()
        .max_by_key(|(_, _, total)| total.unwrap_or(0))
        .map(|(id, _, _)| id.clone())
}

/// Run `<llama_bin> --list-devices` and parse the result.
///
/// A non-zero exit with no parseable device names is reported as a
/// [`BenchError::LlamaFailed`] carrying the stderr tail, so a wrong binary or
/// a missing GPU runtime surfaces as a clear error instead of an empty list.
pub fn list_devices(llama_bin: &Path) -> Result<Vec<DeviceEntry>, BenchError> {
    let output = run_once(llama_bin, &["--list-devices"], LIST_DEVICES_TIMEOUT)?;
    let mut devices = parse_list_devices(&output.stdout);
    if devices.is_empty() {
        devices = parse_list_devices(&output.stderr);
    }
    if devices.is_empty() && !output.success() {
        return Err(BenchError::LlamaFailed {
            cli: llama_bin.display().to_string(),
            args: "--list-devices".to_string(),
            code: output.exit_code,
            stderr: stderr_tail(&output.stderr),
        });
    }
    Ok(devices)
}

/// Build the `llama-bench` argv for a direct prefill measurement.
///
/// `-p N -n 0` is prefill only, `-ngl` puts every layer on the GPU and `-dev`
/// pins the same adapter the e2e run used. Only flags llama-bench has had for
/// several builds are used (`-m`, `-p`, `-n`, `-ngl`, `-dev`, `-r`) so an older
/// managed build fails with a clear error rather than a wrong number.
pub fn build_llama_bench_args(
    model: &Path,
    device: Option<&str>,
    n_gpu_layers: u32,
    prompt_tokens: u32,
    reps: u32,
) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        model.display().to_string(),
        "-p".to_string(),
        prompt_tokens.to_string(),
        "-n".to_string(),
        "0".to_string(),
        "-ngl".to_string(),
        n_gpu_layers.to_string(),
        "-r".to_string(),
        reps.max(1).to_string(),
    ];
    if let Some(device) = device.filter(|device| !device.trim().is_empty()) {
        args.push("-dev".to_string());
        args.push(device.to_string());
    }
    args
}

/// Parse the prefill `t/s` out of `llama-bench`'s default markdown table.
///
/// The table names its columns in a `| model | … | test | t/s |` header and
/// then prints one row per test (`pp512`, `tg128`, …). We locate the header
/// columns by name rather than by position because the column set differs
/// between llama.cpp builds, then take the `pp<N>` row and the leading number
/// of its `t/s` cell (`1234.56 ± 12.34`). Returns `None` for a missing row or
/// an unparseable number so the caller can keep the TTFT-derived figure.
pub fn parse_llama_bench_prefill(stdout: &str) -> Option<f64> {
    let mut columns: Option<(usize, usize)> = None;
    for raw in stdout.lines() {
        let line = raw.trim();
        if !line.starts_with('|') {
            continue;
        }
        let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
        if cells.contains(&"t/s") {
            let test = cells.iter().position(|cell| *cell == "test")?;
            let tps = cells.iter().position(|cell| *cell == "t/s")?;
            columns = Some((test, tps));
            continue;
        }
        let Some((test_col, tps_col)) = columns else {
            continue;
        };
        let Some(test) = cells.get(test_col) else {
            continue;
        };
        if !test.starts_with("pp") {
            continue;
        }
        let cell = cells.get(tps_col)?;
        let value = cell.split_whitespace().next()?.parse::<f64>().ok()?;
        if value.is_finite() && value > 0.0 {
            return Some(value);
        }
    }
    None
}

/// Run `llama-bench -p <prompt_tokens>` and return measured prefill tok/s.
///
/// Best-effort by design: a missing/older `llama-bench`, a non-zero exit or an
/// unparseable table all return [`BenchError`] and the caller keeps the
/// TTFT-derived figure. The command is labelled in errors so a real setup
/// problem is distinguishable from "this build prints a different table".
pub fn run_llama_bench_prefill(
    bench_bin: &Path,
    model: &Path,
    device: Option<&str>,
    prompt_tokens: u32,
    reps: u32,
) -> Result<f64, BenchError> {
    let args = build_llama_bench_args(model, device, 999, prompt_tokens, reps);
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let output = run_once(bench_bin, &arg_refs, LLAMA_BENCH_TIMEOUT)?;
    if !output.success() {
        return Err(BenchError::LlamaFailed {
            cli: bench_bin.display().to_string(),
            args: args.join(" "),
            code: output.exit_code,
            stderr: stderr_tail(&output.stderr),
        });
    }
    parse_llama_bench_prefill(&output.stdout)
        .or_else(|| parse_llama_bench_prefill(&output.stderr))
        .ok_or_else(|| {
            BenchError::InvalidConfig(format!(
                "`{} -p {prompt_tokens}` printed no parseable prefill row",
                bench_bin.display()
            ))
        })
}

/// A direct server-path measurement (`llama-server` + one completion).
///
/// `attune-bench` has no HTTP client, so the CLI measures this through
/// `attune-serve` and folds the numbers in here. Keeping them separate from
/// the cli e2e block means both are reported instead of one replacing the
/// other.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ServerSample {
    /// Decode throughput the server reported, tokens/second.
    pub decode_tps: f64,
    /// Prefill throughput from the server's prompt timing, tokens/second.
    pub prefill_tps: f64,
    /// Time-to-first-token from the server's prompt timing, milliseconds.
    pub ttft_ms: f64,
    /// Prompt tokens the server actually processed.
    pub prompt_tokens: u64,
    /// Decode tokens the server actually generated.
    pub eval_tokens: u64,
}

/// Extra GPU measurements folded into [`GpuE2eResult`] when available.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuExtras {
    /// Direct `llama-bench -p` prefill tok/s.
    pub measured_prefill_tps: Option<f64>,
    /// llama.cpp's own compute-buffer size parsed from the e2e log.
    pub compute_buffer_bytes: Option<f64>,
    /// The `llama-server` measurement, when the CLI could run one.
    pub server: Option<ServerSample>,
}

impl GpuExtras {
    /// Decode figure used for `effective_vram_gbps` / `eta_gpu`: the server
    /// path when measured (it matches what `attune serve` runs), else the cli
    /// e2e path.
    fn preferred_decode(&self, cli_decode_tps: f64) -> (f64, &'static str) {
        match self.server {
            Some(server) if server.decode_tps.is_finite() && server.decode_tps > 0.0 => {
                (server.decode_tps, "server")
            }
            _ => (cli_decode_tps, "cli"),
        }
    }
}
///
/// `effective_vram_gbps` is the decode throughput multiplied by the model
/// weight bytes, i.e. the bandwidth the decode actually streamed. The
/// theoretical value and eta are optional because `attune-bench` does not
/// depend on `attune-estimate`; the CLI fills them from the GPU name when the
/// table knows it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuE2eResult {
    /// Backend device id (`Vulkan1`, `CUDA0`, …).
    pub device: String,
    /// Human-readable device name, when the listing carried one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_name: Option<String>,
    /// Installed build variant that ran: `"vulkan"` or `"cuda12"`.
    pub build: String,
    /// Decode throughput in tokens per second.
    pub decode_tps: f64,
    /// Prefill throughput in tokens per second.
    pub prefill_tps: f64,
    /// Model weight footprint in bytes (the GGUF file size).
    pub weight_bytes: u64,
    /// Effective VRAM bandwidth in decimal GB/s, from the measurement chosen
    /// for calibration (see `decode_source`): `server decode × weight`, else
    /// `decode_tps × weight`.
    pub effective_vram_gbps: f64,
    /// Theoretical VRAM bandwidth in GB/s, when the GPU name is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theoretical_vram_gbps: Option<f64>,
    /// `effective_vram_gbps / theoretical_vram_gbps`, when both are known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_gpu: Option<f64>,
    /// Direct `llama-bench -p 512` prefill tok/s, when that binary ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_prefill_tps: Option<f64>,
    /// llama.cpp's own compute-buffer size, parsed from the verbose e2e log.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_buffer_bytes: Option<f64>,
    /// `llama-server` measurement, when the CLI ran one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server: Option<ServerSample>,
    /// Which path produced `effective_vram_gbps`: `"server"` or `"cli"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_source: Option<String>,
}

impl GpuE2eResult {
    /// Fold a completed e2e result into the GPU measurement block.
    pub fn from_e2e(
        e2e: &E2eResult,
        device: String,
        device_name: Option<String>,
        build: &str,
        weight_bytes: u64,
        theoretical_vram_gbps: Option<f64>,
    ) -> Self {
        Self::from_e2e_with(
            e2e,
            device,
            device_name,
            build,
            weight_bytes,
            theoretical_vram_gbps,
            GpuExtras::default(),
        )
    }

    /// [`Self::from_e2e`] plus the optional direct-prefill and server-path
    /// measurements (#17/#18).
    pub fn from_e2e_with(
        e2e: &E2eResult,
        device: String,
        device_name: Option<String>,
        build: &str,
        weight_bytes: u64,
        theoretical_vram_gbps: Option<f64>,
        extras: GpuExtras,
    ) -> Self {
        let decode_tps = e2e.tok_s;
        let prefill_tps = if e2e.ttft_ms > 0.0 && e2e.ttft_ms.is_finite() {
            let seconds = e2e.ttft_ms / 1_000.0;
            let tps = e2e.prompt_tokens as f64 / seconds;
            if tps.is_finite() {
                tps
            } else {
                0.0
            }
        } else {
            0.0
        };
        let (calibrating_decode_tps, decode_source) = extras.preferred_decode(decode_tps);
        let effective_vram_gbps = calibrating_decode_tps * weight_bytes as f64 / 1e9;
        let eta_gpu = theoretical_vram_gbps
            .filter(|theoretical| *theoretical > 0.0 && effective_vram_gbps.is_finite())
            .map(|theoretical| effective_vram_gbps / theoretical);
        Self {
            device,
            device_name,
            build: build.to_string(),
            decode_tps,
            prefill_tps,
            weight_bytes,
            effective_vram_gbps,
            theoretical_vram_gbps,
            eta_gpu,
            measured_prefill_tps: extras.measured_prefill_tps,
            compute_buffer_bytes: extras.compute_buffer_bytes.or(e2e.compute_buffer_bytes),
            server: extras.server,
            decode_source: Some(decode_source.to_string()),
        }
    }

    /// Effective GPU prefill throughput in TFLOP/s, from the direct
    /// `llama-bench` measurement when present.
    ///
    /// Prefill runs ~2 FLOPs per parameter per token, so
    /// `TFLOP/s = 2 × params × tok/s / 1e12`. Returns `None` when there was no
    /// measured prefill, letting callers keep the documented constant.
    pub fn measured_prefill_tflops(&self, params: u64) -> Option<f64> {
        let tps = self.measured_prefill_tps?;
        if params == 0 || !tps.is_finite() || tps <= 0.0 {
            return None;
        }
        let tflops = 2.0 * params as f64 * tps / 1e12;
        (tflops.is_finite() && tflops > 0.0).then_some(tflops)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- parse_list_devices -----------------------------------------------

    #[test]
    fn parses_vulkan_with_integrated_and_discrete_gpus() {
        let text = "\
Available devices:
  Vulkan0: Intel(R) Graphics (RPL-P) (5934 MiB, 5150 MiB free)
  Vulkan1: NVIDIA GeForce RTX 4050 Laptop GPU (5921 MiB, 5153 MiB free)
";
        let devices = parse_list_devices(text);
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].0, "Vulkan0");
        assert_eq!(devices[0].1, "Intel(R) Graphics (RPL-P)");
        assert_eq!(devices[0].2, Some(5934));
        assert_eq!(devices[1].0, "Vulkan1");
        assert_eq!(devices[1].1, "NVIDIA GeForce RTX 4050 Laptop GPU");
        assert_eq!(devices[1].2, Some(5921));
    }

    #[test]
    fn parses_a_single_cuda_device() {
        let text = "  CUDA0: NVIDIA GeForce RTX 4050 Laptop GPU (6140 MiB, 5075 MiB free)\n";
        let devices = parse_list_devices(text);
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].0, "CUDA0");
        assert_eq!(devices[0].1, "NVIDIA GeForce RTX 4050 Laptop GPU");
        assert_eq!(devices[0].2, Some(6140));
    }

    #[test]
    fn parse_ignores_garbage_lines() {
        let text = "\
Available devices:
not a device line
ggml_vulkan: backend loaded
  : missing id
  Vulkan1: GPU without memory
  Vulkan2: GPU with bad memory (not a number MiB)
";
        let devices = parse_list_devices(text);
        assert_eq!(devices.len(), 2);
        assert_eq!(
            devices[0],
            ("Vulkan1".into(), "GPU without memory".into(), None)
        );
        assert_eq!(
            devices[1],
            ("Vulkan2".into(), "GPU with bad memory".into(), None)
        );
    }

    #[test]
    fn parse_returns_empty_for_empty_or_unrelated_output() {
        assert!(parse_list_devices("").is_empty());
        assert!(parse_list_devices("llama-cli: unrecognized option '--list-devices'\n").is_empty());
    }

    // ---- pick_device -------------------------------------------------------

    fn vulkan_pair() -> Vec<DeviceEntry> {
        vec![
            (
                "Vulkan0".into(),
                "Intel(R) Graphics (RPL-P)".into(),
                Some(5934),
            ),
            (
                "Vulkan1".into(),
                "NVIDIA GeForce RTX 4050 Laptop GPU".into(),
                Some(5921),
            ),
        ]
    }

    #[test]
    fn pick_prefers_the_named_discrete_gpu() {
        let picked = pick_device(&vulkan_pair(), Some("NVIDIA GeForce RTX 4050 Laptop GPU"));
        assert_eq!(picked.as_deref(), Some("Vulkan1"));
    }

    #[test]
    fn pick_matches_the_preferred_name_case_insensitively() {
        let picked = pick_device(&vulkan_pair(), Some("nvidia geforce rtx 4050"));
        assert_eq!(picked.as_deref(), Some("Vulkan1"));
    }

    #[test]
    fn pick_skips_intel_and_chooses_the_largest_discrete_adapter() {
        let devices = vec![
            ("Vulkan0".into(), "Intel(R) Graphics".into(), Some(8192)),
            (
                "Vulkan1".into(),
                "AMD Radeon RX 7800 XT".into(),
                Some(16384),
            ),
            (
                "Vulkan2".into(),
                "NVIDIA GeForce RTX 4060".into(),
                Some(8192),
            ),
        ];
        // No preferred name: the Intel adapter has tied/large memory but must
        // not win against a real discrete card.
        assert_eq!(pick_device(&devices, None).as_deref(), Some("Vulkan1"));
    }

    #[test]
    fn pick_falls_back_to_the_largest_when_everything_is_integrated() {
        let devices = vec![
            ("Vulkan0".into(), "Intel UHD Graphics".into(), Some(4096)),
            (
                "Vulkan1".into(),
                "AMD Radeon(TM) Graphics".into(),
                Some(8192),
            ),
        ];
        assert_eq!(pick_device(&devices, None).as_deref(), Some("Vulkan1"));
    }

    #[test]
    fn pick_returns_none_for_no_devices() {
        assert_eq!(pick_device(&[], None), None);
        assert_eq!(pick_device(&[], Some("NVIDIA")), None);
    }

    // ---- llama-bench prefill ----------------------------------------------

    #[test]
    fn parses_the_prefill_row_out_of_the_markdown_table() {
        let table = "\
| model                          |       size |     params | backend    | ngl | dev     |            test |              t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------- | --------------: | ---------------: |
| qwen3 4B Q4_K_M                |   2.32 GiB |     4.02 B | Vulkan     |  99 | Vulkan1 |            pp512 |  1234.56 \u{00b1} 12.34 |
| qwen3 4B Q4_K_M                |   2.32 GiB |     4.02 B | Vulkan     |  99 | Vulkan1 |            tg128 |     34.56 \u{00b1} 0.12 |
";
        assert_eq!(parse_llama_bench_prefill(table), Some(1234.56));
    }

    #[test]
    fn prefill_parser_finds_columns_by_name_not_position() {
        // A build that prints `t/s` before `test` must still work.
        let table = "\
| model | t/s | test |
| --- | --- | --- |
| m | 987.0 \u{00b1} 1.0 | pp512 |
";
        assert_eq!(parse_llama_bench_prefill(table), Some(987.0));
    }

    #[test]
    fn prefill_parser_returns_none_without_a_pp_row() {
        assert_eq!(parse_llama_bench_prefill(""), None);
        assert_eq!(
            parse_llama_bench_prefill("load_backend: loaded Vulkan backend\n"),
            None
        );
        let tg_only = "\
| model | test | t/s |
| --- | --- | --- |
| m | tg128 | 34.5 \u{00b1} 0.1 |
";
        assert_eq!(parse_llama_bench_prefill(tg_only), None);
    }

    #[test]
    fn bench_args_pin_the_device_layers_and_prompt() {
        let args = build_llama_bench_args(Path::new("/m.gguf"), Some("Vulkan1"), 999, 512, 3);
        assert_eq!(
            args,
            vec![
                "-m", "/m.gguf", "-p", "512", "-n", "0", "-ngl", "999", "-r", "3", "-dev",
                "Vulkan1"
            ]
        );
        let no_device = build_llama_bench_args(Path::new("/m.gguf"), None, 999, 512, 0);
        assert!(!no_device.iter().any(|arg| arg == "-dev"));
        assert_eq!(no_device[no_device.len() - 1], "1");
    }

    #[test]
    fn measured_prefill_tflops_uses_the_direct_measurement() {
        let e2e = sample_e2e(61.5, 250.0);
        let gpu = GpuE2eResult::from_e2e_with(
            &e2e,
            "Vulkan1".into(),
            None,
            "vulkan",
            2_500_000_000,
            Some(192.0),
            GpuExtras {
                measured_prefill_tps: Some(2_000.0),
                ..GpuExtras::default()
            },
        );
        // 2 × 4.02e9 × 2000 / 1e12 = 16.08 TFLOP/s.
        let tflops = gpu.measured_prefill_tflops(4_022_468_096).expect("tflops");
        assert!((tflops - 16.089_872_384).abs() < 1e-9, "{tflops}");
        assert_eq!(gpu.decode_source.as_deref(), Some("cli"));
    }

    #[test]
    fn server_measurement_drives_eta_but_the_cli_figure_is_kept() {
        let e2e = sample_e2e(61.5, 250.0);
        let gpu = GpuE2eResult::from_e2e_with(
            &e2e,
            "Vulkan1".into(),
            None,
            "vulkan",
            2_500_000_000,
            Some(192.0),
            GpuExtras {
                server: Some(ServerSample {
                    decode_tps: 50.0,
                    prefill_tps: 1_800.0,
                    ttft_ms: 284.4,
                    prompt_tokens: 512,
                    eval_tokens: 128,
                }),
                ..GpuExtras::default()
            },
        );
        // The cli measurement stays in `decode_tps`; eta uses the server one.
        assert!((gpu.decode_tps - 61.5).abs() < 1e-9);
        assert!((gpu.effective_vram_gbps - 125.0).abs() < 1e-9);
        assert!((gpu.eta_gpu.expect("eta") - 125.0 / 192.0).abs() < 1e-9);
        assert_eq!(gpu.decode_source.as_deref(), Some("server"));
    }

    #[test]
    fn gpu_result_roundtrips_new_fields_and_old_json_still_parses() {
        let e2e = sample_e2e(61.5, 250.0);
        let gpu = GpuE2eResult::from_e2e_with(
            &e2e,
            "Vulkan1".into(),
            None,
            "vulkan",
            2_500_000_000,
            Some(192.0),
            GpuExtras {
                measured_prefill_tps: Some(2_000.0),
                compute_buffer_bytes: Some(400_000_000.0),
                server: Some(ServerSample {
                    decode_tps: 50.0,
                    prefill_tps: 1_800.0,
                    ttft_ms: 284.4,
                    prompt_tokens: 512,
                    eval_tokens: 128,
                }),
            },
        );
        let json = serde_json::to_string(&gpu).expect("serialize");
        for key in [
            "measured_prefill_tps",
            "compute_buffer_bytes",
            "server",
            "decode_source",
        ] {
            assert!(
                json.contains(&format!("\"{key}\"")),
                "missing {key}: {json}"
            );
        }
        let back: GpuE2eResult = serde_json::from_str(&json).expect("roundtrip");
        assert_eq!(back, gpu);

        // A pre-#17/#18 report has none of the new keys.
        let old = serde_json::json!({
            "device": "Vulkan1",
            "build": "vulkan",
            "decode_tps": 61.5,
            "prefill_tps": 2048.0,
            "weight_bytes": 2_500_000_000u64,
            "effective_vram_gbps": 153.75,
        });
        let parsed: GpuE2eResult = serde_json::from_value(old).expect("old json");
        assert_eq!(parsed.measured_prefill_tps, None);
        assert_eq!(parsed.compute_buffer_bytes, None);
        assert_eq!(parsed.server, None);
    }

    // ---- GpuE2eResult ------------------------------------------------------

    fn sample_e2e(tok_s: f64, ttft_ms: f64) -> E2eResult {
        E2eResult {
            engine: "11804".into(),
            model: "/models/qwen3-4b.gguf".into(),
            prompt_tokens: 512,
            eval_tokens: 128,
            ttft_ms,
            tpot_ms: if tok_s > 0.0 { 1_000.0 / tok_s } else { 0.0 },
            tok_s,
            ram_peak_bytes: 0,
            cpu_avg_pct: 0.0,
            power_avg_watts: None,
            elapsed_ms: 0.0,
            compute_buffer_bytes: None,
        }
    }

    #[test]
    fn from_e2e_derives_effective_bandwidth_and_eta() {
        // 61.5 tok/s * 2.5 GB = 153.75 GB/s; 153.75 / 192 = 0.80.
        let e2e = sample_e2e(61.5, 250.0);
        let gpu = GpuE2eResult::from_e2e(
            &e2e,
            "Vulkan1".into(),
            Some("NVIDIA GeForce RTX 4050 Laptop GPU".into()),
            "vulkan",
            2_500_000_000,
            Some(192.0),
        );
        assert_eq!(gpu.device, "Vulkan1");
        assert_eq!(gpu.build, "vulkan");
        assert!((gpu.decode_tps - 61.5).abs() < 1e-9);
        assert!((gpu.prefill_tps - 2048.0).abs() < 1e-9);
        assert_eq!(gpu.weight_bytes, 2_500_000_000);
        assert!((gpu.effective_vram_gbps - 153.75).abs() < 1e-9);
        assert!((gpu.eta_gpu.expect("eta known") - 0.800_781_25).abs() < 1e-9);
    }

    #[test]
    fn from_e2e_keeps_eta_unknown_when_the_gpu_is_unknown() {
        let gpu = GpuE2eResult::from_e2e(
            &sample_e2e(10.0, 100.0),
            "Vulkan1".into(),
            None,
            "vulkan",
            1_000_000_000,
            None,
        );
        assert_eq!(gpu.theoretical_vram_gbps, None);
        assert_eq!(gpu.eta_gpu, None);
    }
}
