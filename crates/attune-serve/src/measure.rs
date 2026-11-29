//! Measure one completion through `llama-server` (#18).
//!
//! `attune bench --device gpu` historically measured with `llama-cli`, while
//! `attune serve` runs `llama-server`; issue #142 showed the two harnesses can
//! differ by ~2× on the same model. This module spawns the same GPU
//! `llama-server` on an ephemeral loopback port, sends the fixed benchmark
//! prompt once (non-streaming), reads llama.cpp's own `timings` block, and
//! kills the child through [`ServerGuard`].
//!
//! Only the pure parsing/building helpers are unit-tested; the live path is an
//! `#[ignore]` test gated on `ATTUNE_LLAMA_SERVER` + `ATTUNE_TEST_MODEL`, like
//! the existing e2e tests, so CI needs no GPU.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use attune_backend::{health_wait, ServerGuard};
use serde::{Deserialize, Serialize};

use crate::ServeError;

/// How long the server gets to load the model and answer `/health`.
pub const SERVER_LOAD_TIMEOUT: Duration = Duration::from_secs(300);

/// How long one completion may take once the server is healthy.
pub const SERVER_REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

/// Fixed prompt sentence repeated until the target token count is reached.
const PROMPT_UNIT: &str = "The quick brown fox jumps over the lazy dog. ";

/// One `llama-server` measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerE2eResult {
    /// Decode throughput from `timings.predicted_*`, tokens/second.
    pub decode_tps: f64,
    /// Prefill throughput from `timings.prompt_*`, tokens/second.
    pub prefill_tps: f64,
    /// Time-to-first-token from the server's prompt timing, milliseconds.
    pub ttft_ms: f64,
    /// Prompt tokens the server actually processed.
    pub prompt_tokens: u64,
    /// Decode tokens the server actually generated.
    pub eval_tokens: u64,
    /// Wall clock from spawn to the parsed response, milliseconds.
    pub elapsed_ms: f64,
}

/// Inputs for one server measurement.
#[derive(Debug, Clone)]
pub struct ServerMeasureConfig {
    /// Local GGUF path.
    pub model: PathBuf,
    /// `-ngl`: layers to offload (999 for a full-offload GPU run).
    pub n_gpu_layers: u32,
    /// `-dev`: device id (`Vulkan1`, `CUDA0`, …).
    pub device: Option<String>,
    /// `-c`: context window.
    pub ctx_size: u32,
    /// Approximate prompt length in tokens.
    pub prompt_tokens: usize,
    /// `max_tokens` for the completion.
    pub gen_tokens: u32,
    /// `-t`: worker threads, when pinned.
    pub threads: Option<u32>,
}

/// llama.cpp `timings` fields this module relies on.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Timings {
    prompt_n: u64,
    prompt_ms: f64,
    predicted_n: u64,
    predicted_ms: f64,
}

/// Parse the `timings` object out of a `/v1/completions` response body.
///
/// Returns `None` when the body is not JSON, lacks `timings`, or either half
/// is zero/non-finite — the caller then reports no server measurement rather
/// than a fabricated rate.
fn parse_timings(body: &str) -> Option<Timings> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let timings = value.get("timings")?;
    let prompt_n = timings.get("prompt_n")?.as_u64()?;
    let prompt_ms = timings.get("prompt_ms")?.as_f64()?;
    let predicted_n = timings.get("predicted_n")?.as_u64()?;
    let predicted_ms = timings.get("predicted_ms")?.as_f64()?;
    if prompt_n == 0
        || predicted_n == 0
        || !prompt_ms.is_finite()
        || prompt_ms <= 0.0
        || !predicted_ms.is_finite()
        || predicted_ms <= 0.0
    {
        return None;
    }
    Some(Timings {
        prompt_n,
        prompt_ms,
        predicted_n,
        predicted_ms,
    })
}

fn result_from_timings(timings: Timings, elapsed_ms: f64) -> ServerE2eResult {
    let decode_tps = timings.predicted_n as f64 / (timings.predicted_ms / 1_000.0);
    let prefill_tps = timings.prompt_n as f64 / (timings.prompt_ms / 1_000.0);
    ServerE2eResult {
        decode_tps,
        prefill_tps,
        ttft_ms: timings.prompt_ms,
        prompt_tokens: timings.prompt_n,
        eval_tokens: timings.predicted_n,
        elapsed_ms,
    }
}

/// Build the server argv for a measurement.
///
/// Explicit host/port keep the child loopback-only; `-ngl`/`-dev`/`-c` mirror
/// the e2e run so both harnesses measure the same configuration.
fn build_server_args(cfg: &ServerMeasureConfig, port: u16) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        cfg.model.display().to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "-c".to_string(),
        cfg.ctx_size.to_string(),
        "-ngl".to_string(),
        cfg.n_gpu_layers.to_string(),
    ];
    if let Some(device) = cfg
        .device
        .as_ref()
        .filter(|device| !device.trim().is_empty())
    {
        args.push("-dev".to_string());
        args.push(device.clone());
    }
    if let Some(threads) = cfg.threads.filter(|threads| *threads > 0) {
        args.push("-t".to_string());
        args.push(threads.to_string());
    }
    args
}

/// A deterministic prompt of roughly `target_tokens` tokens (4 chars/token).
fn build_prompt(target_tokens: usize) -> String {
    let target_chars = target_tokens.max(1).saturating_mul(4);
    let mut prompt = String::with_capacity(target_chars + PROMPT_UNIT.len());
    while prompt.len() < target_chars {
        prompt.push_str(PROMPT_UNIT);
    }
    prompt
}

/// Pick an ephemeral loopback port for the child.
///
/// Binding and immediately dropping the listener leaves a small race with
/// another process; on a development machine that window is acceptable and is
/// the same technique the launcher tests use. A bind failure is a real error.
fn ephemeral_port() -> Result<u16, ServeError> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|source| {
        ServeError::InvalidConfig(format!("cannot reserve a loopback port: {source}"))
    })?;
    listener
        .local_addr()
        .map(|addr| addr.port())
        .map_err(|source| {
            ServeError::InvalidConfig(format!("cannot read the reserved port: {source}"))
        })
}

fn completion_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .proxy(None)
        .timeout_global(Some(SERVER_REQUEST_TIMEOUT))
        .build()
        .into()
}

/// Spawn `llama-server`, run the fixed prompt once, and return its timings.
///
/// The server is always killed: `guard` owns the child and [`ServerGuard`]'s
/// `Drop` reaps it, including on every error path below.
pub fn measure_server_e2e(
    server_bin: &Path,
    cfg: &ServerMeasureConfig,
) -> Result<ServerE2eResult, ServeError> {
    if !cfg.model.is_file() {
        return Err(ServeError::InvalidConfig(format!(
            "model `{}` is not a readable file",
            cfg.model.display()
        )));
    }
    let started = Instant::now();
    let port = ephemeral_port()?;
    let args = build_server_args(cfg, port);
    let mut guard = ServerGuard::spawn(server_bin, &args)?;
    let health_url = format!("http://127.0.0.1:{port}/health");
    health_wait(&health_url, SERVER_LOAD_TIMEOUT)?;

    let body = serde_json::json!({
        "prompt": build_prompt(cfg.prompt_tokens),
        "max_tokens": cfg.gen_tokens.max(1),
        "temperature": 0.0,
        "stream": false,
    });
    let endpoint = format!("http://127.0.0.1:{port}/v1/completions");
    let response = completion_agent()
        .post(endpoint.as_str())
        .header("Content-Type", "application/json")
        .send(body.to_string().as_str())
        .map_err(|error| ServeError::Chat(format!("server completion failed: {error}")))?;
    let status = response.status().as_u16();
    let mut response = response;
    let text = response
        .body_mut()
        .read_to_string()
        .map_err(|error| ServeError::Chat(format!("cannot read the completion body: {error}")))?;
    // Stop the child before doing anything that could fail: the measurement is
    // already in hand and the next run must not fight for VRAM.
    guard.shutdown();
    if !(200..300).contains(&status) {
        return Err(ServeError::Chat(format!(
            "server returned HTTP {status}: {}",
            text.chars().take(300).collect::<String>()
        )));
    }
    let timings = parse_timings(&text).ok_or_else(|| {
        ServeError::Chat(
            "server response has no usable `timings` block (run a build with timings enabled)"
                .to_string(),
        )
    })?;
    Ok(result_from_timings(
        timings,
        started.elapsed().as_secs_f64() * 1_000.0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_completion_timings_block() {
        let body = r#"{
            "choices": [{"text": "hi"}],
            "timings": {
                "prompt_n": 512,
                "prompt_ms": 256.0,
                "predicted_n": 128,
                "predicted_ms": 4000.0
            }
        }"#;
        let timings = parse_timings(body).expect("timings");
        assert_eq!(timings.prompt_n, 512);
        let result = result_from_timings(timings, 10_000.0);
        assert!((result.prefill_tps - 2000.0).abs() < 1e-9);
        assert!((result.decode_tps - 32.0).abs() < 1e-9);
        assert!((result.ttft_ms - 256.0).abs() < 1e-9);
        assert_eq!(result.prompt_tokens, 512);
        assert_eq!(result.eval_tokens, 128);
    }

    #[test]
    fn rejects_missing_or_zero_timings() {
        for body in [
            "{}",
            r#"{"choices":[]}"#,
            r#"{"timings":{"prompt_n":0,"prompt_ms":1.0,"predicted_n":1,"predicted_ms":1.0}}"#,
            r#"{"timings":{"prompt_n":1,"prompt_ms":0.0,"predicted_n":1,"predicted_ms":1.0}}"#,
            r#"{"timings":{"prompt_n":1,"prompt_ms":1.0,"predicted_n":0,"predicted_ms":1.0}}"#,
            r#"{"timings":{"prompt_n":1,"prompt_ms":1.0,"predicted_n":1,"predicted_ms":0.0}}"#,
            "not json",
        ] {
            assert!(parse_timings(body).is_none(), "{body}");
        }
    }

    #[test]
    fn prompt_is_deterministic_and_long_enough() {
        let prompt = build_prompt(512);
        assert!(prompt.len() >= 512 * 4);
        assert_eq!(prompt, build_prompt(512));
        assert!(prompt.starts_with("The quick brown fox"));
        assert!(build_prompt(1).starts_with("The quick brown fox"));
    }

    #[test]
    fn server_args_pin_loopback_and_the_gpu_config() {
        let cfg = ServerMeasureConfig {
            model: PathBuf::from("/models/q.gguf"),
            n_gpu_layers: 999,
            device: Some("Vulkan1".into()),
            ctx_size: 2048,
            prompt_tokens: 512,
            gen_tokens: 128,
            threads: Some(8),
        };
        let args = build_server_args(&cfg, 8123);
        let expected = vec![
            "-m",
            "/models/q.gguf",
            "--host",
            "127.0.0.1",
            "--port",
            "8123",
            "-c",
            "2048",
            "-ngl",
            "999",
            "-dev",
            "Vulkan1",
            "-t",
            "8",
        ];
        assert_eq!(args, expected);
        let no_optional = ServerMeasureConfig {
            device: None,
            threads: None,
            ..cfg
        };
        let args = build_server_args(&no_optional, 1);
        assert!(!args.iter().any(|arg| arg == "-dev" || arg == "-t"));
    }

    /// Live loopback check; needs a real server binary and model:
    ///
    /// ```text
    /// ATTUNE_LLAMA_SERVER=/path/to/llama-server \
    /// ATTUNE_TEST_MODEL=/path/to/tiny.gguf \
    /// cargo test -p attune-serve measure::tests::real_server_runs_a_completion -- --ignored
    /// ```
    #[test]
    #[ignore = "needs a local llama-server binary and GGUF model"]
    fn real_server_runs_a_completion() {
        let Ok(server) = std::env::var("ATTUNE_LLAMA_SERVER") else {
            eprintln!("ATTUNE_LLAMA_SERVER not set; skipping");
            return;
        };
        let Ok(model) = std::env::var("ATTUNE_TEST_MODEL") else {
            eprintln!("ATTUNE_TEST_MODEL not set; skipping");
            return;
        };
        let cfg = ServerMeasureConfig {
            model: PathBuf::from(model),
            n_gpu_layers: 0,
            device: None,
            ctx_size: 512,
            prompt_tokens: 64,
            gen_tokens: 8,
            threads: Some(2),
        };
        let result = measure_server_e2e(Path::new(&server), &cfg).expect("server measurement");
        assert!(result.decode_tps > 0.0);
        assert!(result.prefill_tps > 0.0);
        assert!(result.prompt_tokens > 0);
    }
}
