# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

Prediction honesty batch: predictions now say which device they model, use llama.cpp's measured compute buffer and direct prefill when a GPU bench supplies them, and calibrate `eta_gpu` from the same `llama-server` harness `serve` runs instead of only `llama-cli`.

### Changed
- **Second feedback round (F1–F10).** `recommend` is documented as the canonical browser and cross-references `tune` without a model. `--arch` now means KV-cache sizing in both commands, with explicit `--layers`/`--kv-heads`/`--head-dim` geometry for `--params` and GGUF/config files that lack the keys. The tune table gained a legend for the GPU `x/y`, stars, TTFT and KV columns, and `recommend`/`estimate`/`tune` headers name the pinned llama.cpp tag (`b12845`).
- **llama.cpp pinned to b12845** (build 12845, commit `b80ec40d0`) so `inkling2_loop` GGUFs load; the loop-slot fix landed in b12611 (#32704). All eight Windows/Linux CPU, Vulkan and CUDA assets were downloaded and their SHA-256 matched the release digests. **The b11804 → b12845 proof rerun passed on 2026-11-29:** Qwen3 4B full 61.62 tok/s, 8B full 35.42, 14B split 7.45, 4B CPU 13.67, every decode and TTFT row inside the documented bands; the 14B split is 1.50× llama.cpp auto-fit (4.96 tok/s). Full table: [docs/benchmark-methodology.md](docs/benchmark-methodology.md#pin-re-validation-b11804--b12845-2026-11-29).
- **First-run UX papercuts.** `recommend` stars the fastest model that fits instead of the heaviest tier, truncates long names so columns stay aligned, shows the catalog date (`cached 2026-11-27`), names the GPU calibration path when GPU rows exist, and labels RAM budgets as `(free now)` in `detect`/`recommend`/`tune`/`estimate`.
- **`bench --quick` names the next step** (CPU and, when present, GPU), and `bench --device gpu` skips the CPU kernels and prints one GPU decode line instead of running the full bench and repeating the e2e line.
- **Portable path and redirect output.** Model paths render with `/` on Windows, `serve` falls back to ASCII `...` when stdout is redirected, and the unknown-model hint explains that non-allow-list publishers work through their `org/model` id (documented in `catalog/README.md`).

### Added
- **`recommend --min-params` and `estimate --max-ram`.** The recommend browser can prune smaller tiers before the stars are assigned (`--min-params 3B`), an honest parameter-count floor instead of an invented quality score; `estimate` can pin its RAM fit to a budget so a different "free now" reading between runs cannot change the OOM answer. `tune --max-ram` now also pins the sweep budget, not just recommend mode.
- **Loop-transformer KV sizing.** `estimate`, `tune` and `recommend` now size a loop transformer's KV cache from the GGUF `loop.start`/`loop.end`/`loop.count` keys or a Hugging Face `loop_config`, and from the per-layer sliding schedule (`attention.sliding_window_pattern`, `local_layer_ids`, `layer_types`). Each core pass keeps its own K/V history, so the cache scales with passes while the weights stay shared: `thinkingmachines/Inkling-2-Mini` resolves to 24 stored layers, 4 full + 20 sliding, and **48 KV applications** (18 full-layer equivalents) instead of the previous 24-layer dense assumption. The catalog's `arch` block carries the mix additively; older catalogs keep the dense count.
- **`thinkingmachines` is a trusted publisher.** The Hugging Face org is in `catalog/publishers.json` (`publishers` and `base_orgs`) and `TRUSTED_PUBLISHERS`, so `estimate --model thinkingmachines/Inkling-2-Mini` resolves the nested `text_config`, and `serve` may download a profile whose source repo is under that org. The catalog generator still drops it because both `thinkingmachines` and the GGUF mirrors tag it `image-text-to-text` (see the PR notes).
- **MoE models are sized from their active experts.** `estimate`, `tune` and `recommend` read `num_experts`/`num_experts_per_tok` from a Hugging Face `config.json` (plus `moe_intermediate_size`, shared experts and `mlp_only_layers`) or `<arch>.expert_count`/`expert_used_count`/`expert_feed_forward_length` from a GGUF header, and stream only the routed experts per token. RAM and VRAM fit still reserve every expert, and the KV cache stays dense — attention does not change on MoE layers. The built-in catalog carries `active_params` for the three Qwen3-30B-A3B entries (30.53B total, 3.35B active), the catalog generator probes the GGUF expert keys, and dense models keep their exact previous numbers.
- **`estimate --device auto|cpu|gpu`.** `gpu` predicts the GPU/CPU layer split from the existing split model and fails with a fix hint when no GPU is usable; `auto` predicts both and picks the faster one, saying which. Human output and `EstimateInputs`/JSON carry a `Device:` label plus a `gpu` plan block (adapter, layers, prefill source).
- **Measured VRAM fit.** `bench --device gpu` parses llama.cpp's own `compute buffer size = … MiB` from the verbose e2e log and stores it; `tune` and `estimate` use it instead of the 150 MiB + 0.05 MiB/token estimate when present. Every GPU report carries `vram_fit` with `free − needed = margin`, and `tune --verbose` prints that margin per config.
- **Direct GPU prefill.** `bench --device gpu` also runs `llama-bench -p 512` and reports the measured pp tok/s next to the TTFT-derived figure; `tune` derives `prefill_tflops` from it instead of the 15 TFLOP/s constant.
- **Server-based GPU calibration.** `bench --device gpu` spawns the managed GPU `llama-server` on an ephemeral loopback port, runs the fixed prompt once, records decode/prefill/TTFT and kills it. `effective_vram_gbps`/`eta_gpu` use that server measurement when available, keeping the `llama-cli` path as fallback (`decode_source` says which).

Serving accuracy batch: a CPU project served with a GPU llama.cpp build from `PATH`, tuning ignored thread count, `--verify` skipped GPU configs, the balanced objective buried throughput, and chat never reported how real speed compared to the prediction.

### Fixed
- **Actionable errors and a clean `bench --save`.** A fully pruned tune now names the binding constraint (RAM/threads/context, `--max-configs` only when the cap dropped configs) instead of suggesting a cap that cannot make an OOM config fit; an unknown quant lists the four accepted names like `--arch` already did. `bench --save` creates nested parents, refuses a directory target with the path, and saves before printing, so `--save` followed by `--calibrate` exits 0 without a late failure.
- **Old catalogs no longer pin a dense MoE decode.** The generator re-probes facts for a known MoE shape when yesterday's entry lacks `active_params`, and resolve-time code (estimate, tune, recommend) falls back to the architecture preset table, so `estimate --model qwen3-30b-a3b` prints the MoE warning and active-based decode even against a pre-MoE cached catalog.
- **CPU serve no longer inherits a GPU llama.cpp build from `PATH`.** `serve`/`run` now swap a PATH GPU build for the managed CPU build and warn; on the reference machine Qwen3 4B CPU decode went from 4.9 to 11.6 tok/s against a 10.9 tok/s `llama-bench` baseline (#142). `tune --verify` prefers the managed CPU `llama-cli` for CPU candidates for the same reason.
- **CPU tuning is thread-aware.** The estimate discounts E cores (`P = logical − physical`, `E = physical − P`, weight 0.6) and scales prefill linearly and decode by `sqrt` of the thread ratio, so half-thread configs no longer tie the full-core default (#9).
- **`tune --verify` measures GPU candidates** with the installed GPU `llama-cli` (Vulkan/CUDA) and `-ngl`/`-dev`, keeping `--top-k`; a broken GPU build warns and falls back to the estimate instead of failing the tune (#10).
- **Balanced objective weighs throughput again.** References are now 50 tok/s and 10 s instead of 1000/1000, which made CPU latency ~500x heavier than decode (#11).
- **Chat reports predicted vs measured speed.** `run`/`serve` persist an additive `measured_performance` block from the proxy metrics snapshot and print `predicted X vs measured Y tok/s`; old profiles parse unchanged (#12, #146).

## [0.7.1] - 2026-11-29

Patch release after M7: the GPU split now offloads the output layer, `estimate` understands LFM2 and hybrid KV caches, and the proof rerun re-validates the M7 numbers.

### Fixed
- **GPU split offloads the output layer.** `tune --device gpu` and the exported profiles now use `-ngl n_layers + 1` instead of capping at `n_layers`, and the split model counts the output layer in its denominator. On the reference machine this is +20.5% decode on Qwen3 4B (49.1 → 59.2 tok/s) and +23.1% on Qwen3 8B (27.2 → 33.5 tok/s) (#150).
- **`tune` keys local GGUF profiles by file path**, so two models with the same file name no longer share one profile (#150).
- **LFM2 configs load** (`block_ff_dim` and friends) and the KV cache is sized from the attention layers only, so hybrid models no longer reserve a full-size KV cache (#151).
- **`estimate` resolves models and defaults like `tune`:** catalog ids, GGUF paths, context and quant defaults now behave the same in both commands (#147).
- **`serve` is confined to loopback and the model directory:** profile downloads land only under `<home>/models/<owner>/<repo>/`, `--host` must be loopback, host checks reject `\` and stop at `/?#`, a stalled download fails after 60 s, and the proxy caps bodies at 32 MiB and rejects non-loopback `Host` headers when no API key is set (DNS rebinding) (#148).

### Docs
- README, catalog, SECURITY and the design specs updated after M7 (#144).
- AMD support status, privacy notes and model-license notes (#152).

### Benchmarks
- Proof rerun 2026-11-29 (post-#150) on the reference RTX 4050 Laptop: dense models reproduce M7 within run noise (4B 59.2 vs 61.5, 8B 33.5 vs 34.6 tok/s), the 14B split is 1.60× llama.cpp auto-fit (7.84 vs 4.91 tok/s), and the CPU 4B is 11.49 tok/s. Full table: [docs/benchmark-methodology.md](docs/benchmark-methodology.md#proof-rerun-2026-11-29-post-150).

### Changed
- Dependency patches: `ureq` 3.5.2, `anyhow` 1.0.105, and `amannn/action-semantic-pull-request` 6.1.4.

### Known issues
- CPU decode through `serve`/`run` on Windows is still about 2× below `llama-bench` (#142).
- The uncalibrated 8B GPU TTFT is +17.4% (predicted 559 ms, measured 476 ms); decode stays within 8.2%.
- MoE models are still estimated as dense, so they are never recommended (V2 scope).

## [0.7.0] - 2026-11-28

M7 GPU: attune uses the GPU the machine already has. It splits a model across GPU and CPU when it doesn't fit in VRAM, and every command takes `--device auto|cpu|gpu`. On the reference RTX 4050 Laptop, `attune run` from an empty home serves on the GPU with no flags, at 3.9× the CPU decode.

### Added
- **`detect`** lists GPUs (name, VRAM total/free, driver) via `nvidia-smi`, with a Windows CIM fallback. `gpu.devices` is additive JSON, and the probes run in parallel (#131).
- **`setup --gpu auto|cpu|vulkan|cuda`:** the catalog pins the llama.cpp Vulkan and CUDA 12 builds (CUDA includes cudart and a minimum driver), installed beside the CPU build in `~/.attune/llama.cpp/<tag>-<variant>`.
  - `auto` adds Vulkan when an NVIDIA/AMD GPU is found (#133).
- **`bench --model <gguf> --device gpu`:** a full-offload e2e on the GPU build, reporting effective VRAM bandwidth and `eta_gpu`.
  - Picks the GPU device (Vulkan lists the iGPU first) and warms up shader compilation before measuring (#135).
- **`tune --device`:** ranks CPU, full-GPU and split configs (`n_gpu_layers`) with a VRAM fit, and saves GPU profiles (#137).
- **`recommend --device`:** judges each model on the GPU, a split or the CPU, with a new `Runs on` column (#138).
- **`serve --device`:** GPU profiles run on the matching GPU build with `-dev <gpu> --fit off -np 1`. `--device cpu` runs any profile on the CPU (#139).
- **`run --device`** (default `auto`): installs the GPU build, tunes and serves on the GPU when one is usable. Profiles are kept per device (#141).

### Changed
- **Profile schema v3:** `engine.variant` and `load_config.gpu_name`, with a v2 → v3 migration. CPU profiles produce byte-identical llama.cpp arguments (#136).
- **The GPU estimate** uses the split model `t ≈ bytes·f/BW_vram + bytes·(1−f)/BW_ram`, with a VRAM fit that keeps token embeddings on the host and a 512 MiB margin (#134, #140).

### Docs
- M7 design spec and the measurement spike: Vulkan is the default build, and attune's own split beats llama.cpp auto-fit by 1.5–2.1× (#130, #132).

### Known issues
- CPU decode through `serve`/`run` on Windows is about 2× below llama-bench (#142).

## [0.6.0] - 2026-11-28

M6 (recommend and downloads) plus the friendly path for new users. You install with one line, see which models suit the machine, and go from a model id to a chat in one command. This is the first release with prebuilt binaries.

### Added
- **One-line install:**
  - `install.ps1` (Windows) and `install.sh` (Linux x64) fetch the latest release and verify it against `SHA256SUMS`.
  - They install to `~/.attune/bin` and add it to the user PATH. Re-running upgrades in place (#127).
  - `release.yml` builds and publishes the Windows and Linux binaries on every `v*` tag (#127).
- **`attune run <model>`:** installs llama.cpp if missing, tunes and saves `~/.attune/profiles/<id>-<quant>.json` (reused while the hardware fingerprint matches), downloads the model, serves it and opens a chat.
  - `--no-chat` only serves; `--retune` forces a fresh tune (#126).
- **`attune chat`:** a streaming terminal chat with any running attune server. It keeps history, and `/clear` and `/bye` work.
  - After each reply it shows `[N tok, X tok/s]`.
  - While a reasoning model thinks, it shows a dim `thinking…` (#122, #126).
- **`attune recommend`:** the model list as its own command, ending with `Next: attune run <id>` (#121).
- `serve --profile` accepts a saved profile name as well as a path (#122).
- `tune --verbose` (#121).
- M6 recommend & downloads: `attune tune` without `--model` lists catalog models that suit this machine (fit verdict, predicted speed and first reply, one pick per size tier, `--max-ram`, `--all`, `--refresh-catalog`, `--json`); `tune --model <catalog id> --save` needs no file and writes a v2 profile with `model.source`; `serve` downloads a missing model after confirmation (`--yes` for scripts); `attune setup` installs the pinned llama.cpp build into `~/.attune`.
- New crate `attune-fetch`: home dir (`ATTUNE_HOME`), HTTPS host allow-list checked on every redirect, resumable SHA-256-verified downloads, zip/tar.gz installs that reject path escapes.
- Model catalog (`attune-catalog/1`): `catalog/snapshot.json` built in, daily `catalog.yml` Action regenerating `catalog.json` on the `catalog` branch via the hidden `attune catalog build`.
- Profile schema v2: optional `model.source` (v1 migrates unchanged).

### Fixed
- Windows power throttling slowed every probe after the first in a process (34.7 -> 12-17 GB/s); probes now opt the process out. `tune` runs HAL detection and the bandwidth probe sequentially.
- Quantized prefill uses 0.40 of the measured int8 peak (llama.cpp's measured share), not the full peak: TTFT error -1.4% / +10.3% on Qwen3 4B/8B.
- `HTTP(S)_PROXY` no longer routes `serve`'s localhost health check and upstream calls through a proxy.
- GGUF head dimension now comes from `attention.key_length` when present (Qwen3 was sized 80/64 instead of 128).
- `attune-backend` declares the `Win32_Security` windows-sys feature it needs.

### Security
- `zip` 2.6.1 -> 9.8.2, fixing 6 RustSec advisories (RUSTSEC-2026-0367/0368/0369/0429/0545/0548) in the llama.cpp archive unpacker. Unpacked zip and tar.gz files keep only `0o777` permission bits, so an archive can never set setuid, setgid or sticky bits (#112).
- The catalog loader rejects model files from repo owners outside `TRUSTED_PUBLISHERS` and llama.cpp assets that are not from `github.com/ggml-org/llama.cpp/releases/download/`. A test keeps the list in sync with `catalog/publishers.json` (#112).
- `SECURITY.md` adds private vulnerability reporting through GitHub Security Advisories and defines what is in scope (#112).

### Changed
- **Plainer output:**
  - Help text has no milestone notes.
  - The `tune` table shows the top 5 configs; scores and pruning are behind `--verbose`.
  - Download progress is one line in MB/GB.
  - Catalog fallbacks show a short notice instead of a raw HTTP error (#121).
- The built-in model list (`catalog/snapshot.json`) is refreshed from the daily catalog: 9 -> 66 models.
  - `qwen3-4b` now resolves to the official Qwen3-4B. Use `qwen3-4b-instruct-2507` for the instruct model.
- Contributor and CI hygiene (#112):
  - Added `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1) and `.github/CODEOWNERS`.
  - GitHub Actions are pinned to commit SHAs, and workflows run with a read-only token.
  - A new `audit` CI job runs `cargo audit`.
  - Dependabot checks cargo and GitHub Actions weekly.
- Dependencies (Dependabot, #113-#117):
  - `thiserror` 1 -> 2
  - `sha2` 0.10 -> 0.11
  - `clap` 4.6.9
  - `ctrlc` 3.5.3
  - `action-semantic-pull-request` 6.1.3

## [0.5.0] - 2026-11-26

M5 (serve) MVP, the estimate accuracy fixes found while re-testing M1-M5 on real models, and the revised M4 target. Acceptance: profile apply 20/20, install to first inference 3 min 38 s (see ROADMAP).

### Changed
- M4 acceptance target revised (#103): instead of "> 20% faster than llama.cpp defaults" (not reachable on a memory-bound CPU), tune must not regress versus defaults (decode -3%, prefill -5% at most) and its calibrated prediction must land within 15% of measured. Met on Qwen3 4B/8B Q4_K_M (2026-11-25: 4B prefill +9%, decode within noise; 8B no regression), so ROADMAP M4 is ✅ again.
- docs: M3/M4 acceptance re-validated on Qwen3 4B/8B Q4_K_M with a held-out protocol (new "Acceptance protocol (M3/M4)" section in `docs/benchmark-methodology.md`, #78). M3 holds: uncalibrated decode -4%..+6%, calibrated held-out median error 0.8-2.8% (max 5.8%). M4 does not: tuned vs defaults on the 4B is **+2.9%** median (target > 20% not met), so the ROADMAP M4 check is now "re-validation pending". The v0.4.0 numbers below (M3 "0%" in-sample, M4 "+25.7%" on SmolLM2-135M) are superseded.

### Added
- `estimate`/`tune --model <file>` accept extension-less GGUF files (detected by the `GGUF` magic, e.g. Ollama blobs), and derive the parameter count from the tensor-info table when `general.parameter_count` is absent (reads up to 32 MiB of header in that case) (#74).

- `attune-bench`: int8 dot-product throughput kernel (AVX-VNNI `vpdpbusd`, AVX2 `vpmaddubsw` fallback, scalar) reported as the optional `int8` block of the bench JSON (`int8_gops`). `attune-hal`: `AVX-VNNI` (CPUID 7.1 EAX bit 4) and `AVX512-VNNI` appear in `simd_flags`.

### Fixed
- #103: `tune` breaks near-ties toward llama.cpp defaults. The grid now lists `-t cores`, `-b 512` and f16 KV first, `n_ubatch` follows `n_batch` (512 for the 512 batch), and the earliest-in-grid config of the same weight format within 5% of the top predicted decode and TTFT is promoted to rank 1. Previously the half-thread, batch-128, q8_0-KV config won on a 3% (sub-error) predicted decode gain and cost about 10-40% real prefill.
- #102: `tune` predicts TTFT from the prompt length (clamped to `n_ctx`) like `estimate`, instead of prefilling the whole context window.
- #70: the read-bandwidth probe uses AVX2 256-bit loads (scalar fallback) and `--quick` takes best-of 20 passes instead of 3 (~0.2 s), cutting run-to-run spread (6 runs: 29.5-33.6 GB/s before, 32.4-34.7 after; llama.cpp implies 30-33 GB/s on the reference machine). `detect` now reports the DIMM's configured speed (`ConfiguredClockSpeed`, 5200 MT/s) instead of the rated one (5600) for the theoretical bandwidth on Windows.
- #69: uncalibrated quantized prefill/TTFT now uses the measured int8 throughput (live quick probe, or `int8` from `--bench-json`) as the compute ceiling instead of the FP32 base-clock peak, with no extra dequant penalty on top of it; fp16 and an explicit `--gflops` keep the FP32 path. `estimate` JSON gains optional `inputs.int8_gops`. The `clock_ghz` docs now say best-effort (Windows reports the base clock). Qwen3 4B/8B TTFT error on the reference machine drops from +45%/+54% to -13%/-3%.
- #75: `tune --save` now records the llama.cpp build observed by `--verify` as `engine.version` (still `unknown (estimate-only)` otherwise) and defaults the profile `name` to `<file stem>-<objective>` instead of the full model path; path separators in the name become `-`. `model.path` is unchanged.
- `estimate --model <file.gguf>` now reads `<arch>.context_length` from the header as the default `--ctx`, matching catalog and `config.json` sources (#73).
- #71: for a GGUF `--model` file, `estimate` and `tune` now use the file size
  as the weight bytes (decode prediction, RAM fit, exported profile
  `size_bytes`) instead of `params x nominal bits-per-weight`, which
  under-counted small models by 10-20%. `--params`, catalog and HF sources keep
  the nominal table. Because the file size is per source, every `--quant` of
  one GGUF now shares the same weight bytes.
- #72: decode now charges the KV cache read at the expected filled length
  (`prompt + gen / 2`, default 576 tokens, capped at `n_ctx`) instead of the
  full context window, so `--ctx` no longer changes the decode estimate. RAM fit
  and `tune` OOM pruning still use the full `n_ctx`. `tune` sizes KV per config
  from its cache type (f16 = 2 B, q8_0 = 34/32 B per element) when the model has
  a KV shape. JSON: `ram_fit.kv_bytes` is unchanged (full-window capacity), but
  `decode_tps` values change.

## [0.4.0] - 2026-10-28

Calibrated sweep plus the M4 acceptance measurement on SmolLM2-135M Q4_K_M.

### Added
- `attune tune --bench-json <PATH> --calibrate [--bench-quant <QUANT>]`:
  fits `eta_mem` / `eta_comp` **once** against the best estimate config and
  applies the same factors to every ranked config (decode scaled, prefill
  divided). Each `RankedConfig` gets an optional `calibration` block with its
  calibrated numbers and cross-workload warnings; `--bench-quant` enables the
  quant-mismatch notice and the bench prompt length drives the prompt-mismatch
  notice.
- `BenchCalibration` and `parse_bench_report` in `attune-estimate`, plus
  `attune_tune::calibrate_ranked`, so `estimate` and `tune` share one
  calibration/parsing path instead of duplicating it.
- `attune tune` human output prints the fitted `eta_mem` / `eta_comp` and the
  bench's measured tok/s / TTFT above the ranking.

### Changed
- `RankedConfig` gains `calibration` (`serde(default)`, omitted when
  uncalibrated, so older JSON still parses).
- `attune-estimate` exports `calibrate_with_bench` (moved out of the CLI) with
  unchanged behavior; `estimate` still fits and applies per report.

### Acceptance (M4)

Measured on SmolLM2-135M Q4_K_M / llama.cpp 0.7.0-dev, Windows x86-64, five
consecutive runs per side:

- llama.cpp defaults (`-m -p <~500-token prompt> -n 32 -c 2048`, no `-t`):
  **125.3 tok/s** median (runs 118.6–136.2).
- `attune tune --objective throughput --verify --top-k 2 --max-configs 8`:
  **157.5 tok/s** median best measured config (runs 141.8–174.5); the winner
  was `q4_k_m ctx=2048 -t 4 n_batch=128`.
- Median-vs-median improvement **25.7%**; best-vs-best **28.1%**. That clears
  the >20% M4 target on these runs, but both sides are noisy on a 135M model,
  so treat the margin as directional rather than a hard guarantee.

Release binary: `attune.exe` = **3,898,368 bytes (3.72 MiB)**, under the
20 MB budget.

## [0.3.2] - 2026-10-27

Model-resolution wiring for `attune estimate` (closes #48). One resolver now
feeds the single- and multi-quant paths, so parameters, KV shape, context and
warnings cannot diverge between them.

### Added
- Resolution order: existing `.gguf` file (header probe) > `org/model`
  Hugging Face id (30-day cache/fetch) > built-in catalog short name >
  manual `--params` (+ optional `--arch`).
- Context resolution: an explicit `--ctx` always wins; otherwise the
  source's documented default (`config.json` `max_position_embeddings` or
  the catalog entry) is used; otherwise the historical 2048.
- `inputs.arch` and `inputs.ctx` in the JSON contract (`serde(default)`;
  older reports still parse), echoing the resolved KV shape and context.
- Pretty `Model: <provider>/<name> (<params>) | Fit: …` line for both the
  single report and the multi-quant table, reusing the existing `RamFit`.

### Changed
- The resolved architecture now drives `kv_per_token`, and the resolved
  context drives both the decode prediction and the RAM-fit check for every
  source — including catalog names and fetched configs, which previously
  ran weights-only.
- `--ctx` is an optional flag instead of a clap default, so omission can be
  told apart from an explicit `2048`.

### Notes
- No new dependencies and no network in tests; fetch/cache policy stays
  covered by the deterministic offline fixtures.

## [0.3.1] - 2026-10-26

Correctness pass over `attune estimate` so M4 tune can safely suggest
models to users. No new commands; predictions get louder about degraded
inputs instead of printing confident wrong numbers.

### Fixed
- Unknown CPU clock falls back to the 1 GHz baseline with an explicit
  warning (pretty + `warnings` report field) instead of refusing to run;
  `--gflops` still overrides everything (#35).
- Decode prediction includes KV-cache bytes (`--arch` presets,
  `--ctx` now honored); a missing `--arch` warns loudly (#37).
- Prefill TTFT scales per quant (`fp16` 1.0, `q8_0` 1.15, `q4` 1.3 as
  initial heuristics) so multi-quant tables rank formats correctly (#38).

### Added
- RAM fit check: `RamFit` block (`weight + kv` vs 90% of available RAM)
  with `OOM: need …, have …` warning instead of tok/s for models that
  cannot load (#36).
- Cross-workload calibration warnings (quant/prompt mismatch, clamped
  eta) plus `--bench-quant` flag; missing `e2e` still reports
  `CalibrationUnavailable` (#39).
- `warnings` report field (omitted when empty; old JSON still parses).

## [0.3.0] - 2026-10-22

Closes **M3 — `attune estimate`**. Roofline decode/prefill prediction,
calibration against a real bench, confidence intervals and multi-config
compares are now in place.

### Added
- `EstimateReport` confidence interval fields: `decode_tps_lo` /
  `decode_tps_hi` and `prefill_ms_lo` / `prefill_ms_hi`, plus a
  `confidence { level, method }` block. Bounds use the symmetric
  `pred × (1 ± spread/100)` formula, where the spread is
  `(best − median) / median` from a full bench read-kernel `KernelStats`.
- `attune-estimate` exports `interval` and `spread_pct_from_stats` as pure,
  unit-tested helpers; `Confidence::measured` / `Confidence::unavailable`
  carry the level (`high`/`medium`/`low`/`unavailable`) and provenance.
- `--quant fp16,q8_0,q4_k_m` multi-config compare: the human output is a
  fastest-first table and `--json` emits `{ schema, model, configs: [...] }`.
  A single `--quant` still emits the existing bare report (backward
  compatible).
- `--spread-pct <PCT>` to supply an explicit half-spread when bandwidth is
  overridden or quick-probed; a full `--bench-json` report supplies the
  measured spread automatically.
- `parse_quants` in `attune-estimate::model` for comma-separated,
  deduplicated weight-format lists.

### Changed
- `--bench-json` is also used as the confidence-spread source; a full report
  gives intervals, a quick report records why they are unavailable.

### Notes
- No new dependencies. Confidence bounds stay `null` when no measured spread
  is available (the quick probe has no median), with the reason in
  `confidence.method`.

## [0.2.0] - 2026-10-21

Closes **M2 — `attune bench`**. New end-to-end llama.cpp decode measurement
on top of the slice-1…5 micro-bench stack.

### Added
- `attune-bench::e2e` — llama.cpp end-to-end decode measurement: TTFT,
  TPOT, decode tok/s, RAM peak, CPU avg, (Linux) power avg. Pure
  derivations from `PerfSummary`, unit-tested on canned input. Manual
  `--ignored` integration test against a real `llama-cli` + GGUF model,
  env-gated (`ATTUNE_LLAMA_CLI` + `ATTUNE_TEST_MODEL`) so CI never runs
  it.
- `attune-bench::BenchReport` — unified report carrying schema,
  mode (`quick`/`full`), bandwidth kernels, FP32 FLOPS, resource usage,
  and the optional e2e block. `schema = "attune-bench/1"`; missing
  fields default via `#[serde(default)]` so older JSON still parses.
- CLI new flags for `--model` users: `--prompt-tokens`, `--gen-tokens`,
  `--ctx`, `--threads`, `--save <PATH>`. `--save` works with or without
  `--model` and writes the same JSON the CLI prints.
- `docs/benchmark-methodology.md` — kernels, working-set sizing, pass
  count, monitor semantics, decode math, and the caveat list (turbo /
  thermal, AVX-512 downclocking, RAPL permission, llama.cpp output
  drift, CI-only smoke sizes).

### Changed
- `attune bench --json` now wraps the bandwidth/flops/resources/e2e
  payload under a top-level `BenchReport` with `schema` + `mode`
  keys (matches the M2 plan's "JSON is the contract" rule; old
  bandwidth-only consumers can still find their `read_gbps` etc. via
  the `bandwidth` sub-key). `--save` mirrors the printed document.
- `attune-cli` thin-CLI rule honoured: argument parsing only, no
  measurement logic in `main.rs` (clap args → `bench::run`).

## [0.1.0] - 2026-10-20
### Added
- Workspace init (`attune-hal`, `attune-cli`) + CI
- `attune detect` stub (CPU logical cores, RAM via sysinfo, `--json`)
