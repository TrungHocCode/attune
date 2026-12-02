//! Command dispatch — every subcommand is a thin call into a library
//! (AGENTS.md §1: no logic in `main.rs`, all of it in the crates).

mod bench;
mod catalog;
mod chat;
mod detect;
mod download;
mod estimate;
mod eval;
mod model;
mod recommend;
mod run;
mod serve;
mod setup;
mod tune;

use anyhow::Result;
use clap::{ArgGroup, Subcommand};
use std::path::PathBuf;

/// Suffix for a RAM figure read from a live probe (not a `--max-ram` budget).
///
/// Every command probes once, so the number is a snapshot that can differ
/// between runs; the shared label keeps that honest without repeating the
/// wording in four renderers.
pub(crate) fn free_now_label() -> &'static str {
    "(free now)"
}

/// The llama.cpp release the reports were planned against.
///
/// The built-in catalog is the source of the pin, so the header cannot drift
/// from the build `setup` installs. Installed variants are named by `setup`;
/// this line keeps the estimate context (build) next to the machine context.
pub(crate) fn engine_label() -> String {
    let tag = attune_estimate::model::registry::pinned_llama_tag()
        .unwrap_or_else(|| "unknown".to_string());
    format!("llama.cpp {tag} (pinned)")
}

#[derive(Subcommand)]
pub enum Command {
    /// Maintainer tooling for the model catalog (used by CI)
    #[command(hide = true, subcommand)]
    Catalog(CatalogCommand),
    /// Install the llama.cpp build attune uses
    Setup {
        /// Download without asking
        #[arg(long)]
        yes: bool,
        /// Re-download the model catalog even if the cached copy is fresh
        #[arg(long)]
        refresh_catalog: bool,
        /// Which llama.cpp build to install: auto (GPU build when a discrete
        /// GPU is found), cpu, vulkan or cuda
        #[arg(long, value_name = "BUILD", default_value = "auto")]
        gpu: attune_backend::GpuRequest,
    },
    /// Show this machine's CPU, memory and GPU
    Detect {
        /// Output machine-readable JSON instead of pretty table
        #[arg(long)]
        json: bool,
    },
    /// Measure memory bandwidth and compute speed (add `--model` for a real
    /// llama.cpp run)
    Bench {
        /// Quick memory-bandwidth sweep (just the read kernel)
        #[arg(long)]
        quick: bool,
        /// Output machine-readable JSON instead of pretty table
        #[arg(long)]
        json: bool,
        /// GGUF model to load-test with llama.cpp (skips the llama.cpp
        /// probe when omitted)
        #[arg(long, value_name = "PATH")]
        model: Option<PathBuf>,
        /// Path to the llama.cpp `llama-cli` binary (default: `--llama-cli`,
        /// then $ATTUNE_LLAMA_CLI, then a PATH search for `llama-cli`/`main`)
        #[arg(long, value_name = "PATH")]
        llama_cli: Option<PathBuf>,
        /// Save the JSON report to this file (in addition to printing it).
        /// With `--model`, the saved file mirrors the printed envelope.
        #[arg(long, value_name = "PATH")]
        save: Option<PathBuf>,
        /// Approximate prefill token count for the e2e run (default 512).
        /// Ignored unless `--model` is also passed.
        #[arg(long, value_name = "N", requires = "model")]
        prompt_tokens: Option<usize>,
        /// Number of decode tokens for the e2e run (default 128).
        /// Ignored unless `--model` is also passed.
        #[arg(long, value_name = "N", requires = "model")]
        gen_tokens: Option<u32>,
        /// Context window size passed to llama.cpp (default 2048).
        /// Ignored unless `--model` is also passed.
        #[arg(long, value_name = "N", requires = "model")]
        ctx: Option<u32>,
        /// Pin llama.cpp to this thread count (-t). Omit to let llama.cpp
        /// decide. Ignored unless `--model` is also passed.
        #[arg(long, value_name = "N", requires = "model")]
        threads: Option<u32>,
        /// Device for the e2e run: `cpu` (default) or `gpu`. `gpu` runs all
        /// layers on an installed Vulkan/CUDA build and requires `--model`.
        #[arg(long, value_enum, default_value = "cpu", requires = "model")]
        device: bench::BenchDevice,
    },
    /// Predict how fast a model will run on this machine
    #[command(group(
        ArgGroup::new("model_source")
            .required(true)
            .args(["model", "params"])
    ))]
    Estimate {
        /// Model source, in priority order: an existing `.gguf` file path
        /// (probed header), an `org/model` Hugging Face id (config.json with
        /// a 30-day cache), or a verified catalog name (e.g. `llama-3.1-8b`).
        /// Mutually exclusive with `--params` / `--arch`.
        #[arg(long, value_name = "NAME_OR_PATH", conflicts_with = "arch")]
        model: Option<String>,
        /// Model size, e.g. `135M`, `1.2B` or `7000000`. Alternative to
        /// `--model` for models outside the catalog.
        #[arg(long, value_name = "SIZE")]
        params: Option<String>,
        /// Weight format(s): `fp16`, `q8_0`, `q4_0` or `q4_k_m` (default).
        /// Comma-separate to compare configs, e.g. `fp16,q8_0,q4_k_m`
        #[arg(long, value_name = "QUANT[,QUANT...]", default_value = "q4_k_m")]
        quant: String,
        /// Override measured memory bandwidth (decimal GB/s); skips the bench
        #[arg(long, value_name = "GBPS")]
        bandwidth_gbps: Option<f64>,
        /// Explicit half-spread percentage for the confidence interval
        /// (e.g. `10` for ±10%). Overrides the spread from `--bench-json`;
        /// needed when bandwidth is overridden or quick-probed.
        #[arg(long, value_name = "PCT")]
        spread_pct: Option<f64>,
        /// Override the FP32 peak (decimal GFLOPS); skips the HAL estimate
        #[arg(long, value_name = "GFLOPS")]
        gflops: Option<f64>,
        /// Architecture preset for KV-cache sizing: `llama-3.1-8b`,
        /// `llama-3.1-70b`, `qwen2.5-7b` or `qwen3-30b-a3b`. Omit to exclude
        /// KV from the decode prediction (a warning says so). Not used with
        /// `--model`; pass the numeric overrides below instead.
        #[arg(long, value_name = "NAME")]
        arch: Option<String>,
        /// Transformer layer count for KV sizing. Overrides the source shape;
        /// with `--params` (or a GGUF/config missing the keys) pass it
        /// together with `--kv-heads` and `--head-dim`.
        #[arg(long, value_name = "N")]
        layers: Option<u32>,
        /// Key/value heads per layer (GQA/MQA), for KV sizing
        #[arg(long, value_name = "N")]
        kv_heads: Option<u32>,
        /// Per-head dimension of K/V, for KV sizing
        #[arg(long, value_name = "N")]
        head_dim: Option<u32>,
        /// RAM budget to plan against instead of the RAM available right now,
        /// e.g. `4G`. Pins the fit check so a different "free now" reading
        /// between runs cannot change the answer.
        #[arg(long, value_name = "SIZE")]
        max_ram: Option<String>,
        /// Prompt/prefill token count used for TTFT (default 512)
        #[arg(long, value_name = "N", default_value_t = 512)]
        prompt_tokens: u64,
        /// Number of decode tokens to estimate (default 128)
        #[arg(long, value_name = "N", default_value_t = 128)]
        gen_tokens: u64,
        /// Context window size used for KV-cache sizing. When omitted, the
        /// model's documented maximum (catalog/config.json/GGUF) is capped at
        /// 4096, the window `tune`/`run` plan for; 4096 when unknown. An
        /// explicit value always wins.
        #[arg(long, value_name = "N")]
        ctx: Option<u32>,
        /// Where to predict: `auto` (the better predicted of CPU/GPU when a
        /// GPU is usable), `cpu` (today's roofline) or `gpu` (layer split;
        /// fails with a fix hint when no GPU is usable)
        #[arg(long, value_enum, default_value = "auto")]
        device: tune::TuneDevice,
        /// Saved `attune bench --json` report to calibrate against. Accepts
        /// either a bare report or the `{ "bench": … }` envelope written by
        /// `attune bench --model --save`. A full report also supplies the
        /// read-kernel spread for confidence intervals.
        #[arg(long, value_name = "PATH")]
        bench_json: Option<PathBuf>,
        /// Calibrate the prediction from `--bench-json` (the report must
        /// contain an `e2e` block with a measured tok/s)
        #[arg(long, requires = "bench_json")]
        calibrate: bool,
        /// Weight format the `--bench-json` run measured (e.g. `q4_k_m`).
        /// The bench report carries no quant, so without this flag no
        /// cross-quant warning can be produced. Used only with `--calibrate`.
        #[arg(long, value_name = "QUANT", requires = "bench_json")]
        bench_quant: Option<String>,
        /// Force a refetch of an `org/model` config instead of using the
        /// 30-day cache. A failed refetch still falls back to the cache or the
        /// embedded catalog.
        #[arg(long)]
        refresh_catalog: bool,
        /// Output machine-readable JSON instead of the human lines
        #[arg(long)]
        json: bool,
    },
    /// Download, tune and chat with a model in one command
    Run {
        /// Catalog model id (same ids as `tune --model`) or a local `.gguf`
        /// path
        #[arg(value_name = "MODEL")]
        model: String,
        /// Weight format to download and tune
        #[arg(long, value_name = "QUANT", default_value = "q4_k_m")]
        quant: String,
        /// Where to run: auto (GPU when one is usable), cpu or gpu
        #[arg(long, value_enum, default_value = "auto")]
        device: tune::TuneDevice,
        /// Download the model and install llama.cpp without asking
        #[arg(long)]
        yes: bool,
        /// Tune again even when a matching saved profile exists
        #[arg(long)]
        retune: bool,
        /// Start the server and print the URL instead of chatting here
        #[arg(long)]
        no_chat: bool,
        /// System prompt sent before the conversation
        #[arg(long, value_name = "TEXT")]
        system: Option<String>,
        /// Path to the llama.cpp `llama-server` binary (default:
        /// $ATTUNE_LLAMA_SERVER, then a PATH search for `llama-server`)
        #[arg(long, value_name = "PATH")]
        llama_server: Option<PathBuf>,
        /// Port llama-server (the upstream) listens on
        #[arg(long, value_name = "PORT", default_value_t = 8081)]
        port: u16,
        /// Interface the OpenAI-compatible proxy binds to. A non-loopback
        /// host is refused unless `--api-key` (or `ATTUNE_API_KEY`) is set.
        #[arg(long, value_name = "HOST", default_value = "127.0.0.1")]
        listen: String,
        /// Port for the OpenAI-compatible proxy
        #[arg(long, value_name = "PORT", default_value_t = 8080)]
        listen_port: u16,
        /// Bearer key clients must send on every route except `/health`.
        /// Also read from `ATTUNE_API_KEY`.
        #[arg(long, value_name = "KEY")]
        api_key: Option<String>,
        /// Seconds to wait for `/health` before giving up
        #[arg(long, value_name = "N", default_value_t = 60)]
        timeout_s: u64,
    },
    /// Run a model from a profile behind an OpenAI-compatible API
    Serve {
        /// Profile file, or the name of a profile saved in ~/.attune/profiles
        #[arg(long, value_name = "PATH_OR_NAME")]
        profile: String,
        /// Path to the llama.cpp `llama-server` binary (default:
        /// $ATTUNE_LLAMA_SERVER, then the profile's installed build)
        #[arg(long, value_name = "PATH")]
        llama_server: Option<PathBuf>,
        /// Where to run the profile: auto (the profile's own device), cpu or
        /// gpu. `cpu` runs a GPU-tuned profile with no offloaded layers.
        #[arg(long, value_enum, default_value_t = tune::TuneDevice::Auto)]
        device: tune::TuneDevice,
        /// Interface llama-server (the upstream) binds to
        #[arg(long, value_name = "HOST", default_value = "127.0.0.1")]
        host: String,
        /// Port llama-server (the upstream) listens on
        #[arg(long, value_name = "PORT", default_value_t = 8081)]
        port: u16,
        /// Interface the OpenAI-compatible proxy binds to. A non-loopback
        /// host is refused unless `--api-key` (or `ATTUNE_API_KEY`) is set.
        #[arg(long, value_name = "HOST", default_value = "127.0.0.1")]
        listen: String,
        /// Port for the OpenAI-compatible proxy
        #[arg(long, value_name = "PORT", default_value_t = 8080)]
        listen_port: u16,
        /// Bearer key clients must send (`Authorization: Bearer <KEY>`) on
        /// every route except `/health`. Also read from `ATTUNE_API_KEY`.
        #[arg(long, value_name = "KEY")]
        api_key: Option<String>,
        /// Seconds to wait for `/health` before giving up
        #[arg(long, value_name = "N", default_value_t = 60)]
        timeout_s: u64,
        /// Launch without validating the profile against this machine
        #[arg(long)]
        force: bool,
        /// Download the profile's model without asking when it is missing
        #[arg(long)]
        yes: bool,
        /// Print one machine-readable JSON line once the upstream is healthy
        /// (the proxy address is printed on stderr)
        #[arg(long)]
        json: bool,
    },
    /// Chat with a running attune server
    Chat {
        /// Base URL of the attune proxy
        #[arg(long, value_name = "URL", default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Bearer key the proxy requires (also read from `ATTUNE_API_KEY`)
        #[arg(long, value_name = "KEY")]
        api_key: Option<String>,
        /// System prompt sent before the conversation
        #[arg(long, value_name = "TEXT")]
        system: Option<String>,
        /// Turn the model's thinking on or off for every request
        /// (default: leave the model's own choice)
        #[arg(long, value_enum, value_name = "MODE")]
        think: Option<chat::ThinkMode>,
    },
    /// Measure a profile's answer quality on the bundled benchmark subsets
    Eval {
        /// Profile file, or the name of a profile saved in ~/.attune/profiles
        #[arg(long, value_name = "PATH_OR_NAME", required_unless_present = "compare")]
        profile: Option<String>,
        /// Run the first 50/25/25/25 rows instead of the full set
        #[arg(long)]
        quick: bool,
        /// Ask the model to think before answering (default: off)
        #[arg(long)]
        thinking: bool,
        /// Benchmarks to run: mmlu_pro,gsm8k,math_500,ifeval (default: all)
        #[arg(long, value_delimiter = ',', value_name = "LIST")]
        only: Vec<eval::BenchmarkArg>,
        /// Where to run: auto (the profile's device), cpu or gpu
        #[arg(long, value_enum, default_value = "auto")]
        device: tune::TuneDevice,
        /// Download the profile's model without asking when it is missing
        #[arg(long)]
        yes: bool,
        /// Print the result document as JSON instead of the summary table
        #[arg(long)]
        json: bool,
        /// Show a table of saved runs instead of running
        #[arg(long)]
        compare: bool,
    },
    /// List catalog models that fit this machine (the canonical browser;
    /// `tune` without a model is the same thing)
    Recommend {
        /// RAM budget to plan against instead of the RAM available right now,
        /// e.g. `4G` (keeps room for other apps)
        #[arg(long, value_name = "SIZE")]
        max_ram: Option<String>,
        /// Keep only models with at least this many parameters, e.g. `3B`.
        /// The catalog ranks by file size, so this is the honest quality
        /// floor: smaller tiers are pruned before the stars are assigned.
        #[arg(long, value_name = "SIZE")]
        min_params: Option<String>,
        /// Where each model should run: auto (the best device for it), cpu or
        /// gpu. `gpu` fails when no usable GPU is detected.
        #[arg(long, value_enum, default_value = "auto")]
        device: tune::TuneDevice,
        /// Show every catalog model and quant
        #[arg(long)]
        all: bool,
        /// Re-download the model catalog even if the cached copy is fresh
        #[arg(long)]
        refresh_catalog: bool,
        /// Output machine-readable JSON instead of the human table
        #[arg(long)]
        json: bool,
    },
    /// Find the fastest llama.cpp settings for a model and save them as a
    /// profile (without `--model`: recommend models, the same as
    /// `attune recommend`; see also `attune recommend` for browsing)
    #[command(group(
        ArgGroup::new("model_source")
            .required(false)
            .args(["model", "params"])
    ))]
    Tune {
        /// Model source, in priority order: an existing `.gguf` file path
        /// (probed header), an `org/model` Hugging Face id, or a verified
        /// catalog name (e.g. `llama-3.1-8b`). Mutually exclusive with
        /// `--params` / `--arch`.
        #[arg(long, value_name = "NAME_OR_PATH", conflicts_with = "arch")]
        model: Option<String>,
        /// Model size, e.g. `135M`, `1.2B` or `7000000`. Alternative to
        /// `--model` for models outside the catalog.
        #[arg(long, value_name = "SIZE")]
        params: Option<String>,
        /// Architecture preset for KV-cache sizing: `llama-3.1-8b`,
        /// `llama-3.1-70b`, `qwen2.5-7b` or `qwen3-30b-a3b`. Reports the
        /// preset name in the header and sizes the KV cache from it. Not used
        /// with `--model`; pass the numeric overrides below instead.
        #[arg(long, value_name = "NAME")]
        arch: Option<String>,
        /// Transformer layer count for KV sizing. Overrides the source shape;
        /// with `--params` (or a GGUF/config missing the keys) pass it
        /// together with `--kv-heads` and `--head-dim`.
        #[arg(long, value_name = "N")]
        layers: Option<u32>,
        /// Key/value heads per layer (GQA/MQA), for KV sizing
        #[arg(long, value_name = "N")]
        kv_heads: Option<u32>,
        /// Per-head dimension of K/V, for KV sizing
        #[arg(long, value_name = "N")]
        head_dim: Option<u32>,
        /// Weight format(s) to rank: `fp16`, `q8_0`, `q4_0` or `q4_k_m`.
        /// Comma-separate to sweep several, e.g. `q4_k_m,q8_0`
        #[arg(long, value_name = "QUANT[,QUANT...]", default_value = "q4_k_m")]
        quant: String,
        /// Ranking objective: `throughput`, `latency` or `balanced`
        #[arg(long, value_name = "NAME", default_value = "balanced")]
        objective: String,
        /// Override measured memory bandwidth (decimal GB/s); skips the bench
        #[arg(long, value_name = "GBPS")]
        bandwidth_gbps: Option<f64>,
        /// Override the FP32 peak (decimal GFLOPS); skips the HAL estimate
        #[arg(long, value_name = "GFLOPS")]
        gflops: Option<f64>,
        /// Where the model runs: auto (GPU when one is usable), cpu or gpu
        #[arg(long, value_enum, default_value = "auto")]
        device: tune::TuneDevice,
        /// Keep at most this many candidates after pruning (default 64)
        #[arg(long, value_name = "N", default_value_t = 64)]
        max_configs: usize,
        /// Save the winning config as a versioned profile JSON file
        #[arg(long, value_name = "PATH")]
        save: Option<PathBuf>,
        /// Profile name recorded in the saved file
        /// (default: `<model>-<objective>`)
        #[arg(long, value_name = "NAME")]
        name: Option<String>,
        /// Verify the best candidates with a real llama.cpp e2e run and
        /// re-score them from the measured numbers. Requires `--model` to be
        /// a local `.gguf` file.
        #[arg(long, requires = "model")]
        verify: bool,
        /// How many of the best estimate configs to verify (default 2)
        #[arg(long, value_name = "N", default_value_t = 2, requires = "verify")]
        top_k: usize,
        /// Path to the llama.cpp `llama-cli` binary (default:
        /// $ATTUNE_LLAMA_CLI, then a PATH search for `llama-cli`/`main`)
        #[arg(long, value_name = "PATH", requires = "verify")]
        llama_cli: Option<PathBuf>,
        /// Approximate prefill token count for the verification run
        /// (default 512)
        #[arg(long, value_name = "N", requires = "verify")]
        prompt_tokens: Option<usize>,
        /// Number of decode tokens for the verification run (default 128)
        #[arg(long, value_name = "N", requires = "verify")]
        gen_tokens: Option<u32>,
        /// Context window for the verification run (overrides each config's
        /// `n_ctx`; default 2048)
        #[arg(long, value_name = "N", requires = "verify")]
        ctx: Option<u32>,
        /// Saved `attune bench --json` report to calibrate the sweep against.
        /// Accepts either a bare report or the `{ "bench": … }` envelope
        /// written by `attune bench --model --save`. The report must contain
        /// an `e2e` block when `--calibrate` is used.
        #[arg(long, value_name = "PATH")]
        bench_json: Option<PathBuf>,
        /// Calibrate every ranked config from `--bench-json`. The eta pair is
        /// fitted once against the best estimate config (decode scaled,
        /// prefill divided), so the whole grid uses the same correction.
        #[arg(long, requires = "bench_json")]
        calibrate: bool,
        /// Weight format the `--bench-json` run measured (e.g. `q4_k_m`).
        /// The bench report carries no quant, so without this flag no
        /// cross-quant warning can be produced. Used only with `--calibrate`.
        #[arg(long, value_name = "QUANT", requires = "bench_json")]
        bench_quant: Option<String>,
        /// RAM budget to plan against instead of the RAM available right now,
        /// e.g. `4G` (keeps room for other apps; also pins the recommend-mode
        /// budget)
        #[arg(long, value_name = "SIZE")]
        max_ram: Option<String>,
        /// Recommend mode: keep only models with at least this many
        /// parameters, e.g. `3B` (prunes smaller tiers before starring)
        #[arg(long, value_name = "SIZE")]
        min_params: Option<String>,
        /// Recommend mode: show every catalog model and quant
        #[arg(long)]
        all: bool,
        /// Re-download the model catalog even if the cached copy is fresh
        #[arg(long)]
        refresh_catalog: bool,
        /// Show every ranked config, the score column and prune details
        #[arg(long)]
        verbose: bool,
        /// Output machine-readable JSON instead of the human table
        #[arg(long)]
        json: bool,
    },
}

/// Run the selected subcommand. All logic lives in `commands::*`.
pub fn dispatch(command: Command) -> Result<()> {
    match command {
        Command::Detect { json } => detect::run(json),
        Command::Catalog(CatalogCommand::Build {
            publishers,
            previous,
            out,
        }) => catalog::build(&publishers, previous.as_deref(), &out),
        Command::Setup {
            yes,
            refresh_catalog,
            gpu,
        } => setup::run(yes, refresh_catalog, gpu),
        Command::Bench {
            quick,
            json,
            model,
            llama_cli,
            save,
            prompt_tokens,
            gen_tokens,
            ctx,
            threads,
            device,
        } => bench::run(
            quick,
            json,
            model.as_deref(),
            llama_cli.as_deref(),
            save.as_deref(),
            prompt_tokens,
            gen_tokens,
            ctx,
            threads,
            device,
        ),
        Command::Estimate {
            model,
            params,
            quant,
            bandwidth_gbps,
            spread_pct,
            gflops,
            arch,
            layers,
            kv_heads,
            head_dim,
            max_ram,
            prompt_tokens,
            gen_tokens,
            ctx,
            bench_json,
            calibrate,
            bench_quant,
            refresh_catalog,
            device,
            json,
        } => estimate::run(
            model.as_deref(),
            params.as_deref(),
            &quant,
            bandwidth_gbps,
            spread_pct,
            gflops,
            arch.as_deref(),
            model::ArchOverrides {
                n_layer: layers,
                n_kv_heads: kv_heads,
                head_dim,
            },
            max_ram.as_deref(),
            prompt_tokens,
            gen_tokens,
            ctx,
            bench_json.as_deref(),
            bench_quant.as_deref(),
            calibrate,
            refresh_catalog,
            device,
            json,
        ),
        Command::Serve {
            profile,
            llama_server,
            device,
            host,
            port,
            listen,
            listen_port,
            api_key,
            timeout_s,
            force,
            yes,
            json,
        } => serve::run(
            &profile,
            llama_server.as_deref(),
            device.into(),
            &host,
            port,
            &listen,
            listen_port,
            api_key.as_deref(),
            timeout_s,
            force,
            yes,
            json,
        ),
        Command::Chat {
            url,
            api_key,
            system,
            think,
        } => chat::run(
            &url,
            api_key.as_deref(),
            system.as_deref(),
            think.map(attune_serve::Thinking::from).unwrap_or_default(),
        ),
        Command::Eval {
            profile,
            quick,
            thinking,
            only,
            device,
            yes,
            json,
            compare,
        } => eval::run(eval::EvalArgs {
            profile,
            quick,
            thinking,
            only,
            device,
            yes,
            json,
            compare,
        }),
        Command::Run {
            model,
            quant,
            device,
            yes,
            retune,
            no_chat,
            system,
            llama_server,
            port,
            listen,
            listen_port,
            api_key,
            timeout_s,
        } => run::run(
            &model,
            &quant,
            yes,
            retune,
            no_chat,
            system.as_deref(),
            llama_server.as_deref(),
            device,
            port,
            &listen,
            listen_port,
            api_key.as_deref(),
            timeout_s,
        ),
        Command::Recommend {
            max_ram,
            min_params,
            device,
            all,
            refresh_catalog,
            json,
        } => tune::run_recommend(
            max_ram.as_deref(),
            min_params.as_deref(),
            all,
            refresh_catalog,
            device,
            json,
        ),
        Command::Tune {
            model,
            params,
            arch,
            layers,
            kv_heads,
            head_dim,
            quant,
            objective,
            bandwidth_gbps,
            gflops,
            device,
            max_configs,
            save,
            name,
            verify,
            top_k,
            llama_cli,
            prompt_tokens,
            gen_tokens,
            ctx,
            bench_json,
            calibrate,
            bench_quant,
            max_ram,
            min_params,
            all,
            refresh_catalog,
            verbose,
            json,
        } => tune::run(tune::TuneOptions {
            model: model.as_deref(),
            params: params.as_deref(),
            arch: arch.as_deref(),
            arch_overrides: model::ArchOverrides {
                n_layer: layers,
                n_kv_heads: kv_heads,
                head_dim,
            },
            quant: &quant,
            objective: &objective,
            bandwidth_gbps,
            gflops,
            device,
            max_configs,
            save: save.as_deref(),
            name: name.as_deref(),
            verify: tune::VerifyArgs {
                enabled: verify,
                top_k,
                llama_cli: llama_cli.as_deref(),
                prompt_tokens,
                gen_tokens,
                ctx,
            },
            bench_json: bench_json.as_deref(),
            bench_quant: bench_quant.as_deref(),
            calibrate,
            recommend: tune::RecommendArgs {
                max_ram: max_ram.as_deref(),
                min_params: min_params.as_deref(),
                all,
                refresh_catalog,
            },
            json,
            verbose,
            quiet: false,
        }),
    }
}

#[derive(Subcommand)]
pub enum CatalogCommand {
    /// Regenerate catalog.json from the Hugging Face API
    Build {
        /// Generator config (allow-lists, quants, llama.cpp pin)
        #[arg(long, default_value = "catalog/publishers.json")]
        publishers: PathBuf,
        /// Yesterday's catalog: reused header facts and the shrink guard
        #[arg(long)]
        previous: Option<PathBuf>,
        /// Where to write the new catalog
        #[arg(long)]
        out: PathBuf,
    },
}

#[cfg(test)]
mod tests {
    use super::Command;
    use clap::{CommandFactory, Parser};

    fn collect_long_help(command: &clap::Command, out: &mut Vec<String>) {
        out.push(command.clone().render_long_help().to_string());
        for sub in command.get_subcommands() {
            collect_long_help(sub, out);
        }
    }

    #[test]
    fn recommend_parses_its_flags() {
        let cli = crate::Cli::try_parse_from([
            "attune",
            "recommend",
            "--max-ram",
            "4G",
            "--all",
            "--json",
        ])
        .expect("recommend should parse");
        match cli.command {
            Command::Recommend {
                max_ram,
                min_params,
                device,
                all,
                refresh_catalog,
                json,
            } => {
                assert_eq!(max_ram.as_deref(), Some("4G"));
                assert_eq!(min_params, None);
                assert_eq!(device, super::tune::TuneDevice::Auto);
                assert!(all);
                assert!(!refresh_catalog);
                assert!(json);
            }
            _ => panic!("expected the recommend subcommand"),
        }
    }

    #[test]
    fn min_params_and_numeric_arch_flags_parse_on_both_browsers() {
        let cli = crate::Cli::try_parse_from(["attune", "recommend", "--min-params", "3B"])
            .expect("recommend min-params");
        match cli.command {
            Command::Recommend { min_params, .. } => assert_eq!(min_params.as_deref(), Some("3B")),
            _ => panic!("expected recommend"),
        }
        let cli = crate::Cli::try_parse_from([
            "attune",
            "tune",
            "--params",
            "7B",
            "--layers",
            "32",
            "--kv-heads",
            "8",
            "--head-dim",
            "128",
            "--min-params",
            "2B",
        ])
        .expect("tune geometry");
        match cli.command {
            Command::Tune {
                layers,
                kv_heads,
                head_dim,
                min_params,
                ..
            } => {
                assert_eq!((layers, kv_heads, head_dim), (Some(32), Some(8), Some(128)));
                assert_eq!(min_params.as_deref(), Some("2B"));
            }
            _ => panic!("expected tune"),
        }
    }

    #[test]
    fn run_parses_model_quant_yes_and_no_chat() {
        let cli = crate::Cli::try_parse_from([
            "attune",
            "run",
            "qwen3-4b",
            "--quant",
            "q8_0",
            "--yes",
            "--no-chat",
        ])
        .expect("run should parse");
        match cli.command {
            Command::Run {
                model,
                quant,
                yes,
                no_chat,
                retune,
                ..
            } => {
                assert_eq!(model, "qwen3-4b");
                assert_eq!(quant, "q8_0");
                assert!(yes);
                assert!(no_chat);
                assert!(!retune);
            }
            _ => panic!("expected the run subcommand"),
        }
    }

    #[test]
    fn run_parses_the_device_flag() {
        let cli = crate::Cli::try_parse_from(["attune", "run", "qwen3-4b", "--device", "gpu"])
            .expect("run should parse");
        match cli.command {
            Command::Run { device, .. } => {
                assert_eq!(device, super::tune::TuneDevice::Gpu);
            }
            _ => panic!("expected the run subcommand"),
        }

        let cli = crate::Cli::try_parse_from(["attune", "run", "qwen3-4b"])
            .expect("run should parse without --device");
        match cli.command {
            Command::Run { device, .. } => assert_eq!(device, super::tune::TuneDevice::Auto),
            _ => panic!("expected the run subcommand"),
        }
    }

    #[test]
    fn tune_parses_the_device_flag() {
        let cli = crate::Cli::try_parse_from(["attune", "tune", "--model", "x", "--device", "gpu"])
            .expect("tune should parse");
        match cli.command {
            Command::Tune { device, .. } => {
                assert_eq!(device, super::tune::TuneDevice::Gpu);
            }
            _ => panic!("expected the tune subcommand"),
        }

        let cli = crate::Cli::try_parse_from(["attune", "tune", "--model", "x"])
            .expect("tune should parse without --device");
        match cli.command {
            Command::Tune { device, .. } => assert_eq!(device, super::tune::TuneDevice::Auto),
            _ => panic!("expected the tune subcommand"),
        }
    }

    #[test]
    fn estimate_parses_the_device_flag_and_defaults_to_auto() {
        let cli =
            crate::Cli::try_parse_from(["attune", "estimate", "--model", "x", "--device", "gpu"])
                .expect("estimate should parse --device");
        match cli.command {
            Command::Estimate { device, .. } => assert_eq!(device, super::tune::TuneDevice::Gpu),
            _ => panic!("expected the estimate subcommand"),
        }
        let cli = crate::Cli::try_parse_from(["attune", "estimate", "--model", "x"])
            .expect("estimate should parse without --device");
        match cli.command {
            Command::Estimate { device, .. } => assert_eq!(device, super::tune::TuneDevice::Auto),
            _ => panic!("expected the estimate subcommand"),
        }
    }

    #[test]
    fn estimate_defaults_to_q4_k_m_and_keeps_comma_lists() {
        let cli =
            crate::Cli::try_parse_from(["attune", "estimate", "--model", "qwen3-4b-instruct-2507"])
                .expect("estimate should parse without --quant");
        match cli.command {
            Command::Estimate { quant, ctx, .. } => {
                assert_eq!(quant, "q4_k_m");
                assert_eq!(ctx, None);
            }
            _ => panic!("expected the estimate subcommand"),
        }

        let cli = crate::Cli::try_parse_from([
            "attune",
            "estimate",
            "--model",
            "qwen3-4b",
            "--quant",
            "fp16,q8_0",
            "--ctx",
            "2048",
        ])
        .expect("comma list parses");
        match cli.command {
            Command::Estimate { quant, ctx, .. } => {
                assert_eq!(quant, "fp16,q8_0");
                assert_eq!(ctx, Some(2_048));
            }
            _ => panic!("expected the estimate subcommand"),
        }
    }

    #[test]
    fn chat_parses_the_think_flag() {
        let cli = crate::Cli::try_parse_from(["attune", "chat", "--think", "off"])
            .expect("chat --think off should parse");
        match cli.command {
            Command::Chat { think, .. } => {
                let thinking = think.map(attune_serve::Thinking::from).unwrap_or_default();
                assert_eq!(thinking, attune_serve::Thinking::Off);
            }
            _ => panic!("expected the chat subcommand"),
        }

        let cli = crate::Cli::try_parse_from(["attune", "chat"])
            .expect("chat should parse without --think");
        match cli.command {
            Command::Chat { think, .. } => {
                let thinking = think.map(attune_serve::Thinking::from).unwrap_or_default();
                assert_eq!(thinking, attune_serve::Thinking::Default);
            }
            _ => panic!("expected the chat subcommand"),
        }
    }

    #[test]
    fn eval_parses_only_and_compare() {
        let cli = crate::Cli::try_parse_from(["attune", "eval", "--compare"])
            .expect("eval --compare should parse without a profile");
        match cli.command {
            Command::Eval {
                profile,
                compare,
                only,
                ..
            } => {
                assert_eq!(profile, None);
                assert!(compare);
                assert!(only.is_empty());
            }
            _ => panic!("expected the eval subcommand"),
        }

        let cli = crate::Cli::try_parse_from([
            "attune",
            "eval",
            "--profile",
            "qwen3-8b",
            "--only",
            "gsm8k,ifeval",
        ])
        .expect("eval --only should parse");
        match cli.command {
            Command::Eval { only, compare, .. } => {
                assert!(!compare);
                assert_eq!(
                    only,
                    vec![
                        super::eval::BenchmarkArg::Gsm8k,
                        super::eval::BenchmarkArg::Ifeval
                    ]
                );
            }
            _ => panic!("expected the eval subcommand"),
        }
    }

    #[test]
    fn eval_parses_quick_thinking_device_yes_and_json() {
        let cli = crate::Cli::try_parse_from([
            "attune",
            "eval",
            "--profile",
            "qwen3-8b",
            "--quick",
            "--thinking",
            "--device",
            "cpu",
            "--yes",
            "--json",
        ])
        .expect("eval flags should parse");
        match cli.command {
            Command::Eval {
                profile,
                quick,
                thinking,
                device,
                yes,
                json,
                compare,
                ..
            } => {
                assert_eq!(profile.as_deref(), Some("qwen3-8b"));
                assert!(quick);
                assert!(thinking);
                assert_eq!(device, super::tune::TuneDevice::Cpu);
                assert!(yes);
                assert!(json);
                assert!(!compare);
            }
            _ => panic!("expected the eval subcommand"),
        }
    }

    #[test]
    fn eval_requires_a_profile_unless_compare_is_used() {
        let error = crate::Cli::try_parse_from(["attune", "eval"])
            .err()
            .expect("profile is needed");
        let text = error.to_string();
        assert!(text.contains("--profile"), "{text}");
    }

    #[test]
    fn help_text_has_no_milestone_notes() {
        let root = crate::Cli::command();
        let mut help = Vec::new();
        collect_long_help(&root, &mut help);
        assert!(help.len() > 1, "expected the root and its subcommands");
        for text in help {
            assert!(
                !text.to_ascii_lowercase().contains("slice"),
                "milestone note left in help:\n{text}"
            );
            let bytes = text.as_bytes();
            for window in bytes.windows(3) {
                if window[0] == b'(' && window[1] == b'M' && window[2].is_ascii_digit() {
                    panic!("milestone note left in help:\n{text}");
                }
            }
        }
    }
}
