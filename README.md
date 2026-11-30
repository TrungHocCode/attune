# attune — Tune LLM inference to your hardware

> [!NOTE]
> Beta (v0.7.x). One-line install, `recommend`, `run` and `chat` work on CPU and GPU
> (Linux/Windows x86-64; NVIDIA/AMD via Vulkan, CUDA opt-in). Not production-ready yet.

[![CI](https://github.com/TrungHocCode/attune/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/TrungHocCode/attune/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## What it does

Running a Large Language Model (LLM) locally usually means downloading gigabytes
first and asking questions later: *will it fit? GPU, CPU, or split? Why is it
slow?* Datasheet numbers are typically only 60–85% of what you really get.

Attune answers that **before you download**, in three steps:

1. **Detect** your hardware: CPU, SIMD, cache, RAM and GPUs (name, VRAM, driver).
2. **Measure** its real capability: memory bandwidth, FLOPS, then end-to-end
   inference speed with llama.cpp, on the CPU and the GPU.
3. **Place and serve**: recommend models that fit *your* machine, split them across
   GPU and CPU when they don't fit in VRAM (**1.6× faster than llama.cpp's own
   auto-offload** on a 14B), and serve any GGUF behind an OpenAI-compatible API
   with Prometheus metrics (TTFT/TPOT/tok/s).

Flag tuning (`tune`) is a byproduct: on memory-bound hardware the defaults already
sit on the roofline, so attune guarantees a profile that never loses to them and
spends its effort where the wins are — the model choice and the GPU split.

If you already know your flags, `llama-bench` measures them; attune answers the
earlier question — *which model fits this machine, and where should its layers
live* — and then serves it with live TTFT/TPOT metrics that a bare benchmark
doesn't give you.

## Quick start

**1. Install** (one line, no Rust needed):

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/TrungHocCode/attune/v0.7.1/install.ps1 | iex
```

```bash
# Linux x86-64
curl -fsSL https://raw.githubusercontent.com/TrungHocCode/attune/v0.7.1/install.sh | sh
```

The installer downloads the latest release, checks its SHA-256, puts `attune` in
`~/.attune/bin` and adds that folder to your PATH. Open a new terminal afterwards.
Windows SmartScreen may warn the first time, because the binary is not code-signed yet.
Run the same line again to upgrade.

> **PowerShell note:** native tools sometimes write progress to stderr, which
> Windows PowerShell can surface as a red `NativeCommandError` even on success.
> Trust `$LASTEXITCODE` (`0` means success), and if you need clean output for a
> log or script, use `attune detect 2>&1 | Out-String`.

**2. See which models suit this machine:**

```powershell
attune recommend
```

```
Machine: RAM 35.8 GB/s, 7.3 GB for models (free now) · catalog cached 2026-11-27 · GPU NVIDIA GeForce RTX 4050 Laptop GPU 5.8 GB · llama.cpp b12845 (pinned)

  Model                      Quant    Download    RAM      Speed  First reply  Runs on        Fit
★ granite 4.0 1b             q4_k_m     1.0 GB   0.1 GB  134.6 tok/s        0.1 s  GPU            ✅
• Ministral 3 14B Reasoni... q4_k_m     8.2 GB   3.8 GB    8.4 tok/s        1.2 s  GPU+CPU 25/40  ✅
• granite 4.2 3b             q4_k_m     2.2 GB   0.2 GB   71.2 tok/s        0.2 s  GPU            ✅
  ...
Next: attune run granite-4.0-1b
```

`★` is the fastest model that fits; `•` is the best of each size tier. On a machine
without a GPU, the `Runs on` column says `CPU`, and speeds are about 4–5× lower for
models that would fit on a GPU. The RAM figure is probed fresh each run, hence the
`(free now)` label.

`attune recommend` is the canonical way to browse the catalog; `attune tune` with no
`--model` runs the same ranking (its help says so too).


**3. Run it and chat:**

```powershell
attune run qwen3-4b-instruct-2507
```

`attune run` handles everything else:
- installs llama.cpp the first time;
- tunes the settings for your hardware and saves them;
- downloads and verifies the model, asking first;
- opens a chat in the terminal. `/bye` quits.

The next `attune run` of the same model reuses the saved settings.

The same server works with any OpenAI-compatible app:
- `attune run <model> --no-chat` serves at `http://127.0.0.1:8080/v1`;
- `attune chat` talks to a running server from another terminal.

Predictions are uncalibrated (about ±25%; within ±10% decode on the reference machine).
`attune recommend --max-ram 4G` plans against a RAM budget instead of the RAM free right now,
and `--all` lists every model and quant. `--min-params 3B` prunes smaller tiers before the
stars are assigned: the ranking is honest about file size, so parameter count is the
documented quality floor rather than an invented score.

### CPU or GPU

attune uses your NVIDIA GPU automatically when it has one (via llama.cpp's Vulkan build). AMD GPUs get the Vulkan build installed too, but tuning and serving stay on the CPU for now because their VRAM can't be detected yet. If the model doesn't fit in VRAM, attune splits it between GPU and CPU.

You can choose with `--device` on `estimate`, `recommend`, `tune`, `run` and `serve`:

```powershell
attune run qwen3-4b-instruct-2507                  # auto: GPU when usable
attune run qwen3-4b-instruct-2507 --device cpu     # always on the CPU
attune run qwen3-4b-instruct-2507 --device gpu     # must use the GPU (explains what is missing)
attune estimate --model qwen3-4b --device gpu      # split prediction for the GPU
attune setup --gpu cuda                            # optional: NVIDIA CUDA build (~660 MB, faster prefill)
```

On an RTX 4050 Laptop, a 4B model decodes about 4× faster on the GPU than on the CPU. A 14B model split across GPU and CPU runs 1.5× faster than llama.cpp's own automatic offload.

### Where files go

Everything lives in `~/.attune` (`%USERPROFILE%\.attune` on Windows):

| Folder | What | Size |
|---|---|---|
| `bin/` | the `attune` binary | ~10 MB |
| `llama.cpp/` | the pinned llama.cpp build | ~50 MB |
| `models/` | downloaded GGUF models | 0.5–10 GB each |
| `profiles/` | tuned settings, one file per model | a few KB |

To keep models on another drive, set `ATTUNE_HOME` before installing:
- PowerShell: `$env:ATTUNE_HOME = "D:\attune"`
- Linux: `export ATTUNE_HOME=/data/attune`

To use it permanently, set it as a user environment variable. To uninstall, delete the folder and remove its `bin` from your PATH.

### Privacy and model licenses

attune sends no telemetry. The only network use is fetching the model catalog, Hugging Face model configs, the pinned llama.cpp build and the models themselves (plus the installer's release check).

Downloaded models keep their own licenses — Qwen, Mistral, Llama and others each have theirs. MIT covers attune itself; check the model's Hugging Face page (or the catalog `license` field) before redistributing a model.

To build from source instead, see [CONTRIBUTING.md](CONTRIBUTING.md#build-from-source).

## Usage

```powershell
attune detect              # pretty hardware table
attune detect --json       # machine-readable JSON (the contract)
attune bench --quick       # fast memory-bandwidth probe
attune bench               # full bandwidth + FLOPS report
attune bench --json        # machine-readable report
attune bench --model m.gguf --device gpu             # measure the GPU (VRAM bandwidth) for calibration
attune estimate --model smollm2-135m --quant q4_k_m   # predict before running
attune tune --model smollm2-135m --objective throughput  # rank configs
attune tune --model smollm2-135m --save profile.json     # export best profile
attune tune --model qwen3-8b --device gpu                # GPU / GPU+CPU split configs only
attune tune --params 7B --layers 32 --kv-heads 8 --head-dim 128  # manual KV geometry
attune recommend --max-ram 4G --all                    # every model under a 4 GB budget
attune setup --yes                                      # install the pinned llama.cpp build (+ Vulkan GPU build when a GPU is found)
attune serve --profile profile.json                     # serve a profile (file path or saved name)
attune run qwen3-4b-instruct-2507                       # setup + tune + download + serve + chat
attune chat --url http://127.0.0.1:8080                 # chat with a running server
```

While serving, the proxy answers `GET /v1/metrics` (JSON) and `GET /metrics`
(Prometheus text) with measured TTFT, TPOT, tok/s, request counters, and
llama-server RSS.

The proxy listens on `127.0.0.1` by default. Any other `--listen` host is
refused unless `--api-key <KEY>` (or `ATTUNE_API_KEY`) is set; with a key every
route except `/health` needs `Authorization: Bearer <KEY>`. On Windows,
llama-server is killed with attune even on a hard kill.

`estimate --model` accepts a catalog name, an `org/model` Hugging Face id
(30-day cache, offline fallback), or a local GGUF path:

```powershell
attune estimate --model smollm2-135m --quant q4_k_m
attune estimate --model HuggingFaceTB/SmolLM2-135M --quant q4_k_m
attune estimate --model .\models\smollm2-135m-q4_k_m.gguf --quant q4_k_m
attune estimate --params 135M --arch llama-3.1-8b --quant q4_k_m --ctx 2048
```

`--ctx` overrides the model's documented context default; without either, the
historical 2048 is used.

JSON output is the stable contract for scripting; the pretty table is for humans.

## Platform support

| Platform        | Status | Notes                              |
|-----------------|--------|------------------------------------|
| Linux (x86-64)  | ✅ Full | RAPL power readings where permitted |
| Windows (x86-64)| ✅ Full | RAM speed via CIM, no RAPL          |
| NVIDIA GPU      | ✅ Vulkan (default), CUDA 12 opt-in | Measured on an RTX 4050 Laptop (Windows); Linux GPU path untested on real hardware |
| AMD GPU         | Best-effort | Vulkan build; detected by name only, VRAM unknown (no tuning on the GPU yet) |
| Intel iGPU      | CPU only | Listed by `detect`; not used for inference |
| macOS / ARM64   | Planned | After MVP                           |

## Roadmap

M1 `detect` ✅ · M2 `bench` ✅ · M3 `estimate` ✅ · M4 `tune` ✅ · M5 `serve` ✅ (MVP) · M6 recommend & downloads ✅ · M7 GPU ✅

Details, acceptance criteria, and status live in [ROADMAP.md](ROADMAP.md).
GitHub issues and milestones are the source of truth for what lands next.

## Development

```powershell
cargo test --workspace
cargo clippy --workspace -- -D warnings
cargo fmt --check
cargo run -p attune-cli -- detect
```

The workspace is split into focused crates (`attune-hal`, `attune-bench`,
…). See [AGENTS.md](AGENTS.md) for agent rules and architecture constraints.
Minimum supported Rust is stable (edition 2021, no nightly features).

## Contributing

Contributors of all skill levels are welcome! Please read
[CONTRIBUTING.md](CONTRIBUTING.md), open an issue first for large changes,
and note that `main` is protected — all changes go through PRs with green CI
on Ubuntu and Windows.

## License

MIT — see [LICENSE](LICENSE).
