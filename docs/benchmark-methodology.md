# Benchmark methodology

This page documents how `attune bench` actually measures numbers, so a
user can tell which knob moves which figure and where the hidden
ceilings live. Read it before treating a single `attune bench` output as
ground truth on shared hardware.

## Kernels

The M2 benches live in `crates/attune-bench/src/`. Three families:

* **Memory bandwidth** — read / write / copy. STREAM-style: 256 MiB
  working set (raised to ≥ 4× L3, clamped to ≤ ¼ of available RAM),
  spread across the physical core count, 1 warm-up pass discarded,
  5 timed passes for full mode, 3 for `--quick`. Bytes per pass are
  counted directly by the kernel; seconds come from a wall-clock
  `Instant` around the parallel `std::thread::scope`. GB/s is decimal
  (`1e9` bytes), the same convention vendor DRAM figures use.
* **FP32 FMA throughput** — tight FMA loop on per-thread L1-resident
  float buffers (8 KiB each, 16 KiB total per thread — well below L1d).
  Path is decided at runtime via stable `is_x86_feature_detected!` with a
  raw-cpuid fall-back if the OS disabled a feature after boot (e.g.
  AVX-512-downclocking BIOS options). 3 warm-up passes, 3 timed passes
  in full mode.
* **End-to-end llama.cpp decode** — `--model <path>` spawns the user-
  supplied `llama-cli` with portable flags (`-m -p -n -c` plus optional
  `-t`), scrapes the `llama_perf` block from stderr, and folds RAM / CPU
  / (Linux) power readings into the `e2e` block.

## Int8 dot-product kernel (`int8.rs`)

llama.cpp's quantized prefill runs on int8 dot products, so FP32 FMA is the
wrong compute ceiling for q8_0 / q4_* prefill (issue #69: llama.cpp reached
665 GFLOPS effective on an 8B model, above the 563 GFLOPS FP32 "peak").
`attune bench` therefore also measures `u8 x i8 -> i32` multiply-accumulate
throughput and reports it as `int8` (`int8_gops`, `best_gops`, `path`,
`threads`, `reps`). One multiply-add counts as 2 ops, like FLOPs, and GOPS is
decimal.

* **Paths**: AVX-VNNI `vpdpbusd` (`_mm256_dpbusd_avx_epi32`, stable on
  rustc 1.99, runtime-gated on `avxvnni`), else AVX2 `vpmaddubsw` +
  `vpmaddwd` + `vpaddd`, else scalar.
* **Tile**: a 2 x 4 register tile (6 loads per 8 dot-product instructions)
  over L1-resident buffers with 8 accumulators, like a real int8 GEMM
  micro-kernel. One fresh load pair per instruction is load-port bound and
  under-reports the multiply units.
* **Budget**: about 70 ms per timed pass on AVX-VNNI (fewer iterations on
  slower paths), 1 warm-up + 3 timed passes, one worker per physical core.
* **Where it is used**: `estimate` / `tune` without `--gflops` run this quick
  probe (after the bandwidth probe, never alongside it) or read the `int8`
  block of `--bench-json`, and use it as the prefill ceiling for quantized
  formats. fp16 keeps the FP32 ceiling; an explicit `--gflops` keeps the old
  FP32-for-everything behaviour. The measured ceiling already includes the
  quantized-matmul cost, so the heuristic dequant penalty is not applied on
  top of it (llama.cpp reached 90-95% of the measured int8 ceiling on
  Q4_K_M); the penalty still applies to the FP32 ceiling.
* Old bench JSON without the `int8` field still parses (`serde(default)`).

## Working-set sizing

`BandwidthConfig::full_from_hardware` chooses a buffer that is:

* at least the larger of `DEFAULT_BUFFER_MIB` (`256` MiB) and `4 × L3`
  (L3 wins on a 96 MiB L3 CPU → 384 MiB working set),
* at most `1/4` of currently-available RAM (so the bench never pushes
  the page cache out and skews itself),
* rounded down to a MiB boundary,
* never below the `MIN_BUFFER_MIB` (`16` MiB) floor.

The full-mode copy kernel allocates 2× that, since it bills both the
read and the write of every element.

## Read kernel (issue #70)

The read kernel is a wrapping sum of every `u64` word: AVX2 (runtime-detected)
with four independent 256-bit accumulators over 128 B per iteration, scalar
fallback elsewhere. Findings on the reference laptop (Core 5 210H, 1 DIMM
DDR5-5200, 41.6 GB/s theoretical): a threads {4,6,8,12} x buffer {256 MiB,
1 GiB} x reps {3,10} sweep shows the scalar and AVX2 kernels share the same
~35 GB/s ceiling (best pass), thread count and buffer size barely matter, and
llama.cpp decode implies 30-33 GB/s (qwen3 8B/4B Q4_K_M, file size x tg128).
The run-to-run spread comes from short samples (a 256 MiB pass is ~8 ms), so
`--quick` takes best-of 20 passes (~0.2 s) instead of 3, and uses AVX2 loads
so the kernel is never the limiter. Theoretical bandwidth uses the DIMM's
configured speed (`ConfiguredClockSpeed`) when non-zero, else the rated
`Speed`.

## Pass count and stats

`FULL_REPS` is 5 for full mode, `DEFAULT_REPS` is 20 for `--quick`.
Each kernel reports the *median* GB/s and the *best-of* GB/s (the full
sweep reports both; quick reports only the best-of). Median is the
robust figure (a noisy rep cannot drag it), best is the headline (a
rep ran at peak).
Spread (`(max - min) / median × 100 %`) is pure and exposed in
`bandwidth::spread_pct` for callers that want to sanity-check their
own run.

## Resource monitor

100 ms sampling period on a dedicated thread (`attune-resource-monitor`),
clamped to ≥ 10 ms so the per-tick overhead does not dominate the
period. Aggregates RAM peak, total CPU % (across all cores, so a
saturated 16-thread kernel reports ≈ 1600 %, not 100 %), and Linux
RAPL-derived watts. Power is *strictly* best-effort: a non-Linux
platform, a missing `/sys/class/powercap`, or a run too short for one
delta → `power_avg_watts: null`. Monitoring never fails a bench.

## Decode math (`e2e.rs`)

Three pure derivations from the `PerfSummary` scraped out of
`llama_perf`:

* `ttft_ms(perf) = perf.prompt_eval_ms` — the prefill wall clock is the
  time before the first generated token lands, so it stands in for
  time-to-first-token.
* `tpot_ms(perf) = perf.eval_ms / perf.eval_tokens` — milliseconds per
  generated token, the inverse of decode throughput.
* `tok_s(perf) = 1_000 / tpot_ms` — tokens per second over the decode
  phase. `0.0` on any unmeasurable input — never `NaN`, never `Inf`.

The decode row in the human report and the `tok_s` / `tpot_ms` /
`ttft_ms` fields in JSON are computed by these functions, so a canned
`PerfSummary` is enough to verify them — see `e2e::tests`.

The decode-byte figure from the M2 plan formula (decode is
memory-bound, `tok/s ≈ bandwidth / bytes_weights`) is computed by the
later `attune estimate` slice from this bench's `tok_s` plus the
hardware context. M2 deliberately *measures* what the model actually
did; M3 derives a roofline number from it.

## Estimate math & calibration

`attune estimate` turns measured hardware numbers into a prediction:

* **Decode (memory-bound):** `tok/s = bandwidth / (params × bytes_per_param)`.
  `bytes_per_param` comes from the `BITS_PER_WEIGHT` table in
  `crates/attune-estimate/src/model.rs`, which uses the real llama.cpp block
  layouts rather than rounded labels: FP16 16.0, Q8_0 8.5008, Q4_0 4.5,
  Q4_K_M 4.8944 bits per weight (0.6118 B/param for Q4_K_M). The figure is
  **weights only**; the KV cache grows with context and is not modelled yet.
* **Prefill (compute-bound):**
  `ms = 2 × params × prompt_tokens / (GFLOPS × 1e9) × 1000`.
* **Ridge:** `AI* = FLOPS_peak / BW` in FLOP per byte. Decode's arithmetic
  intensity is `1 / bytes_per_param`; below the ridge it is memory-bound,
  at or above it compute-bound.

Calibration (`--bench-json <PATH> --calibrate`) reads a saved
`attune bench --model` report — either the bare `BenchReport` or the
`{ "llama": …, "bench": … }` envelope written by `--save` — and fits two
scalar correction factors:

```text
eta_mem  = measured_tok_s / roofline_tok_s
eta_comp = roofline_prefill_ms / measured_ttft_ms
calibrated_decode_tps = roofline_tok_s × eta_mem
calibrated_ttft_ms    = roofline_prefill_ms / eta_comp
```

Both etas are clamped to `0.05 ..= 1.5`. Decode is a throughput ratio;
prefill *time* scales inversely, so it is applied as a divisor. The ratio
absorbs everything the roofline leaves out for this slice: KV-cache traffic,
dequantisation and attention overhead, scheduling, and the gap between the
quoted FP32 peak and the precision llama.cpp actually runs. A report with no
`e2e` block (or a non-positive `tok_s`) fails cleanly as
`CalibrationUnavailable` instead of guessing. On the canned fixture
(246.9 tok/s predicted vs 55.6 tok/s measured) `eta_mem ≈ 0.225` and the
calibrated figure reproduces the measurement — zero error by construction.
Pass the same `--prompt-tokens` value used for `attune bench --model`, so the
roofline prefill and the measured TTFT cover the same prompt length; otherwise
the TTFT ratio is comparing two different workloads (the eta clamp keeps it
bounded, but it is not meaningful).

**Median choice.** The bandwidth input is the kernel's *median* GB/s (full
mode), so one noisy rep cannot drag the roofline. The e2e input is already a
whole-decode-phase average (`eval_ms / eval_tokens`), which is the steady-state
number a user sees rather than a single first-token sample.

**FP32-vs-inference precision caveat.** `--gflops` (and the HAL theoretical
peak) is FP32. llama.cpp's prefill usually runs FP16 or quantised kernels, so
the quoted peak is an *upper bound*, not a like-for-like measurement. Treat
`eta_comp` as an empirical fudge factor, not as "compute utilisation"; do not
read `eta_comp < 1` as wasted silicon without checking the kernel's actual
precision first.

## Acceptance protocol (M3/M4)

A milestone acceptance number is only published when it comes from this
protocol. The original M3 "0% error" (fit and scored on the same report) and
M4 "+25.7%" (135M model, 5 consecutive runs per side) did not, and are
superseded.

* **Reference models are 4B or larger** (Qwen3 4B Q4_K_M, Qwen3 8B
  Q4_K_M). SmolLM2-135M is a CI smoke size only: its run-to-run spread
  (168.8 vs 227.2 tok/s for the same command in one day) is larger than the
  effects being measured.
* **M3 uncalibrated:** `attune estimate` vs the measured value
  (`llama-bench` tg128 / pp512, `-r 3`, default threads; also the e2e runs).
  Pass `--ctx 2048` to `estimate` so KV sizing matches the bench (a GGUF's
  header context, e.g. 262144 for Qwen3-4B-2507, otherwise sizes the KV cache
  at 24 GB and reports OOM).
* **M3 calibrated:** fit eta on ONE `attune bench --model` run, then score the
  calibrated decode/TTFT against at least 4 other (held-out) runs. Report the
  per-run error, the median and the min-max. Never score against the fit run.
* **M4:** ALTERNATING default/tuned runs (D,T,D,T,...) with the same prompt
  and generation length: at least 5 runs per side, or at least 2 rounds of
  `llama-bench -r 3` per side. Report decode and prefill for each side. Pass
  = tuned is no more than 3% slower at decode and 5% slower at prefill than
  defaults (revised target, #103).
* **Record** power source, power plan, background load, llama.cpp build and
  the attune commit next to every table.

### Results (2026-11-23)

Conditions: Intel Core 5 210H (8C/12T), 15.6 GB RAM (7.6-9.2 GB free), AC
power, Windows "Balanced" plan, browser (Edge) and the Claude desktop app
open but idle (highest CPU-time processes), nothing else started; every
bench/run strictly sequential. llama.cpp b11804 (`0.7.0-dev`, CPU
`alderlake` backend), attune `2bcf0ff`. Default llama.cpp threads = 8.

**M3, uncalibrated** (target < 25%; error = (estimate - measured) / measured,
ctx 2048):

| Model | Metric | Estimate | llama-bench (default `-t 8`) | Error | vs attune e2e runs (llama-cli) |
|---|---|---|---|---|---|
| Qwen3 4B Q4_K_M | decode tok/s | 12.34 | 11.67 ± 0.44 (11.96 ± 0.19 on a second `-t 8` run) | +5.8% (+3.2%) | +14.0% to +16.0% (e2e 10.64-10.83) |
| Qwen3 4B Q4_K_M | TTFT, 512 tok | 6173 ms | 7038 ms (pp512 72.75 ± 0.51; 6484 ms on the second run, pp512 78.97) | -12.3% (-4.8%) | n/a |
| Qwen3 8B Q4_K_M | decode tok/s | 5.87 | 6.12 ± 0.12 | -4.1% | +0.1% to +4.7% (e2e 5.61-5.86) |
| Qwen3 8B Q4_K_M | TTFT, 512 tok | 9702 ms | 12380 ms (pp512 41.36 ± 0.18) | -21.6% | n/a |

Met, but note the 8B TTFT is within 4 points of the limit, and on the 4B the
`llama-cli` decode path that `attune bench`/`tune` drive is ~8% slower than
`llama-bench` (10.8 vs 11.7 tok/s), so the error depends on which baseline is
used. `-t 12` (all logical cores) is slower for decode (11.03 ± 0.11).

**M3, calibrated, held-out** (target < 12%): eta fitted on `attune bench`
e2e run 1 (`--ctx 2048 --bench-quant q4_k_m --calibrate`, prompt 464 tokens),
scored on e2e runs 2-5.

| Model | Metric | Fit run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Median error | Min-max |
|---|---|---|---|---|---|---|---|---|
| 4B | decode tok/s measured | 10.83 | 10.81 | 10.70 | 10.64 | 10.78 | | |
| 4B | decode error | (fit) | +0.2% | +1.1% | +1.8% | +0.4% | +0.8% | +0.2% to +1.8% |
| 4B | TTFT ms measured | 6112 | 6486 | 6329 | 6211 | 6245 | | |
| 4B | TTFT error | (fit) | -5.8% | -3.4% | -1.6% | -2.1% | -2.8% | -5.8% to -1.6% |
| 8B | decode tok/s measured | 5.61 | 5.62 | 5.86 | 5.85 | 5.66 | | |
| 8B | decode error | (fit) | -0.2% | -4.3% | -4.1% | -0.8% | -2.5% | -4.3% to -0.2% |
| 8B | TTFT ms measured | 11787 | 12018 | 11812 | 11795 | 11589 | | |
| 8B | TTFT error | (fit) | -1.9% | -0.2% | -0.1% | +1.7% | -0.2% | -1.9% to +1.7% |

Met. This only says the calibration transfers between runs of the same
workload on the same machine; it is not a prediction for a different model or
quant (the uncalibrated table above is that).

**M4, Qwen3 4B Q4_K_M** (target > 20% over llama.cpp defaults):

* Tuned profile from `attune tune --objective throughput --verify --top-k 2
  --max-configs 8`: `-t 8 -tb 8 -c 2048 -b 128 -ub 128 --flash-attn on
  --cache-type-k q8_0 --cache-type-v q8_0` (tune measured 10.6 tok/s for it
  and 10.2 for the runner-up, `-t 4`).
* Defaults: `llama-cli -m <4B> -p <464-token prompt> -n 128 -c 2048 -st -v`,
  no other flags. Tuned: the same plus the flags above. Same prompt, 5
  alternating D,T,D,T,... runs, decode rate from llama.cpp's own timing line.

| | Runs (tok/s) | Median | Min-max |
|---|---|---|---|
| default | 10.95, 10.73, 10.74, 10.70, 10.77 | 10.74 | 10.70-10.95 |
| tuned | 10.89, 11.06, 11.07, 11.05, 10.85 | 11.05 | 10.85-11.07 |

Median-vs-median **+2.9%**, best-vs-best +1.1%: **target not met**. Decode on
this machine is memory-bound (~33 GB/s against 2.4 GB of weights per token),
so no thread/batch/KV setting can beat the roofline the defaults already sit
on. The tuned profile was also **slower at prefill**: prompt eval median 59.1
vs 70.8 tok/s (TTFT 7856 vs 6551 ms, +19.9%), probably because `-ub 128` shrinks
the prefill micro-batch (not isolated).

Observation (fixed in #102): `tune`'s estimate-only TTFT column showed
22982 ms for every candidate, versus 6173 ms from `attune estimate`, because
it prefilled the whole context window instead of the prompt.

### M4 re-run with the revised target (2026-11-25)

The "> 20% over defaults" target was replaced (#103) by: **(1) no
regression**, meaning tuned is at most 3% slower at decode and 5% slower at
prefill than llama.cpp defaults, and **(2)** calibrated prediction within
15% (already shown by the held-out table above).

Isolating the old regression (Qwen3 4B, `llama-bench -p 512 -n 128 -r 2`):

| Config | pp512 tok/s |
|---|---|
| llama.cpp defaults (`-t 8`, ub 512, f16 KV) | 71.4 |
| `-t 8`, ub 512, q8_0 KV, flash-attn | 64.6 |
| `-t 8`, ub 128, q8_0 KV, flash-attn | 60.2 |
| `-t 4`, ub 128 or 512, q8_0 KV | 42.7-47.7 |

Decode (tg128) ranged 7.3-11.4 tok/s for all of them, which is run noise. The
estimate cannot tell threads, batch or KV type apart, so they tied and grid
order picked the half-thread, batch-128 point. After #103 (`dfb156d`), `tune
--save` picks `-t 8 -b 512 -ub 512`, f16 KV, flash-attn on, for both
models.

Conditions: as 2026-11-23, but 3.4-4.7 GB RAM free and Edge busy. Defaults
vs tuned (`-t 8 -b 512 -ub 512 -fa 1 -ctk f16 -ctv f16`), `llama-bench -p 512
-n 128 -r 3`, alternating D,T,D,T:

| Model | Metric | Defaults (round 1, 2) | Tuned (round 1, 2) | Verdict |
|---|---|---|---|---|
| Qwen3 4B | pp512 tok/s | 63.6, 70.0 | 72.6, 72.8 | no regression (+9%) |
| Qwen3 4B | tg128 tok/s | 11.36, 10.69 | 9.55, 11.30 | within noise |
| Qwen3 8B | pp512 tok/s | 41.0, 43.3 | 43.2, 41.9 | no regression |
| Qwen3 8B | tg128 tok/s | 6.05, 6.69 | 6.85, 6.84 | no regression (+5%) |

Uncalibrated `tune` prediction for the same profiles: 4B decode 13.8 tok/s
vs ~11.0 measured (**+25%**; the probe read 35.2 GB/s, and five `bench
--quick` runs gave 31.3-34.6), TTFT 5864 vs ~7043 ms (-17%); 8B decode 6.6 vs
~6.7 (-1.5%), TTFT 11893 vs ~12047 ms (-1.3%). Under load llama.cpp gets
about 80% of the probe's bandwidth, so the uncalibrated decode error moves
from +6% (2026-11-23) to +25% (today). After one calibration run it stays
under 6%.

Raw per-run JSON/logs are kept outside the repo.

### M6 recommend acceptance (2026-11-27)

Conditions: Windows 11, Core 5 210H, 15.6 GB RAM (2.4-5.4 GB free), AC,
Balanced plan, Discord/Edge/Claude open; llama.cpp b11804 CPU; branch
`feat/m6-recommend`.

**Probe fixes found here.** Windows 11 power throttling (EcoQoS) slowed every
probe after the first in one process: 34.7, then 12-17 GB/s (and the int8
probe likewise), while llama.cpp (which opts out) sustained ~30 GB/s. Every
probe now opts the process out first; `tune` reads 34.7-36.4 GB/s on 5 runs
(was 13.3-36.2). With an unthrottled int8 probe (~1700 GOPS), llama.cpp
prefill reaches 649 (4B) and 727 (8B) GOPS, so quantized prefill now uses
`INT8_PREFILL_EFFICIENCY = 0.40`. The earlier M3 TTFT numbers above were taken
with the throttled probe.

**Recommend accuracy** (uncalibrated `attune tune --all --json`, prompt 512,
ctx 4096, vs `llama-bench -p 512 -n 128 -r 3`, default threads):

| Model (catalog file) | Decode pred. | Decode meas. | Error | TTFT pred. | TTFT meas. | Error |
|---|---|---|---|---|---|---|
| Qwen3 0.6B Q8_0 | 47.60 | 45.31 | +5.1% | 926 ms | 1978 ms | -53.2% |
| Qwen3 4B Instruct 2507 Q4_K_M | 13.01 | 11.88 | +9.5% | 6252 ms | 6341 ms | -1.4% |
| Qwen3 8B Q4_K_M | 6.57 | 6.73 | -2.4% | 12730 ms | 11539 ms | +10.3% |

Decode target (< 25%) met. Tiny models' first reply is overhead-dominated and
under-predicted (0.6B -53%); known limit. MoE models are now sized from their
routed experts: Qwen3-30B-A3B (30.53B total, 3.35B active) streams the same
~2 GB per token as a 3B model, while its RAM/VRAM footprint still counts all 128
experts. KV cache sizing is unchanged — attention is dense on every MoE layer.

**Zero manual downloads:** empty `ATTUNE_HOME`, llama.cpp removed from PATH,
release binary: `setup --yes` +5.6 s, `tune` (recommend) +11.6 s, `tune --model
qwen3-0.6b --quant q8_0 --save` +19.8 s, `serve --yes` healthy +67.1 s, first
reply +67.9 s, including the 24 MB llama.cpp and 0.64 GB model downloads.

**Offline** (`HTTP(S)_PROXY` pointed at a closed port): recommend warned and
used the built-in catalog; serving an already-downloaded profile answered.
This check found that the proxy variables also captured `serve`'s localhost
health check; fixed.

**Download safety:** a download killed at 76 MB resumed from 10% and finished
verified; a profile with a tampered SHA-256 was rejected with nothing left on
disk.

## Caveats

These are real failure modes the bench will not catch:

* **CPU turbo / thermal throttling.** A kernel that runs for ~5 s
  boots in the turbo bin, then settles to a lower clock as thermals
  trip. The `tok/s` on a long run is the *steady-state* number, not
  the headline. Compare two machines with the same total wall-clock,
  not the same hand-picked first rep.
* **AVX-512 downclocking.** Some Intel CPUs halve the AVX-512 clock
  (sometimes to 0.8× base) when AVX-512 instructions run. The FLOPS
  kernel reports the *achieved* GFLOPS, which already reflects the
  derate — but a naive comparison against `theoretical_gflops` will
  read as 50 % of peak even on a healthy box. The probe reads
  `is_x86_feature_detected!` at runtime, so it can fall back to AVX2
  or scalar if the OS disabled AVX-512 entirely after boot.
* **RAPL permission.** Linux's RAPL energy counters live under
  `/sys/class/powercap` and need read access per-package; on a locked-
  down workstation or a container that drops `/sys`, `power_avg_watts`
  comes back as `null` rather than an estimate. Treat absent power as
  *"we could not measure it here"*, never as zero watts.
* **llama.cpp output drift.** Perf block wording has changed at least
  three times across b-versions (`prompt eval time`, `prompt
  processing time`, …). `parse_perf` is tolerant by design: it
  recognises the markers, *rejects* the `total time` line so it cannot
  be mistaken for the decode half, and reports `None` for any half or
  empty block — the safe failure mode is "no number" rather than "a
  wrong number". Vendors that reformat llama.cpp lines will keep
  working as long as they keep a `… ms / … tokens` shape.
* **CI runs only smoke sizes.** The bandwidth smoke tests use 8 MiB
  buffers and 1 thread; the FLOPS smoke runs a single core. CI cannot
  exercise the full sweep, the e2e path, or any real llama.cpp binary.
  Use the `--ignore`d integration tests against a real build to
  validate accuracy before tagging a release.

## Cross-platform notes

* **Linux:** RAPL power (when permitted), full memory speed from
  sysinfo, sysinfo child-pid monitoring for the e2e phase.
* **Windows:** no RAPL (so `power_avg_watts: null`), memory speed from
  CIM (`crates/attune-hal/src/memory.rs`), sysinfo process monitoring
  for the e2e phase via `Process::memory()`. The e2e thread-pin works
  the same way it does on Linux.
* **macOS / ARM64:** not yet targeted (AGENTS.md §1). The bandwidth /
  FLOPS kernels fall back to scalar + platform-default thread count;
  monitoring returns `power_avg_watts: null`. M3 or later will gate
  ARM NEON paths.

## M7 GPU spike (2026-11-28)

This measurement settles the two open decisions in
`docs/superpowers/specs/2026-11-28-gpu-design.md`.

**Setup:**
- Machine: RTX 4050 Laptop 6 GB (driver 561.00, about 5.9 GB free) + Core 5 210H, Windows 11.
- llama.cpp b11804 in three builds: CPU, `win-vulkan-x64` (37 MB), and `win-cuda-12.4-x64` plus cudart (about 660 MB).
- Vulkan lists the Intel iGPU as `Vulkan0` and the RTX 4050 as `Vulkan1`, so runs pass `-dev Vulkan1`.
- Models: Qwen3 4B Instruct 2507, Qwen3 8B and Qwen2.5 14B Instruct, all Q4_K_M.

**1. Build choice (`llama-bench -p 512 -n 128 -r 2`, decode tok/s; prefill in brackets):**

| Model | `-ngl` | CPU | Vulkan | CUDA 12.4 |
|---|---|---|---|---|
| 4B | 99 | 12.6 (76) | 61.5 (1883) | 61.4 (2673) |
| 8B | 36 | 6.5 (40) | 27.0 (916) | 28.4 (1403) |
| 8B | 28 | | 17.0 | 17.6 |
| 14B | 28 | 4.0 (21) | 7.3 (376) | 7.4 (500) |
| 14B | 20 | | 4.9 | 4.9 |

- Decode is memory-bound: Vulkan is within 5% of CUDA at every point.
- CUDA prefill is 1.3–1.5× faster.
- Flash-attention on CUDA 4B: prefill +2%, decode −1%.
- **Decision (a): Vulkan is the default GPU build.** CUDA isn't >15% faster at decode, and Vulkan is 18× smaller and runs on any vendor. CUDA stays available through `setup --gpu cuda`, for prefill-heavy use.

**2. llama.cpp auto-fit vs a chosen `-ngl`.**

Auto-fit means `llama-server` defaults: `-ngl auto --fit on` and 4 slots. A chosen `-ngl` uses `-c 4096 -np 1 --fit off`. Decode is from one 128-token completion; VRAM is used memory, including about 220 MB for the desktop.

| Model | Build | Auto-fit | Chosen `-ngl` (VRAM used) |
|---|---|---|---|
| 8B | CUDA | 16.7 tok/s (4.1 GB) | 37 → **34.6** (5.4 GB) · 36 → 30.1 · 34 → 25.6 · 32 → 22.2 |
| 8B | Vulkan | 13.9 tok/s (4.0 GB) | 37 → **34.0** (5.4 GB) |
| 14B | CUDA | 4.9 tok/s (4.0 GB) | 30 → 7.9 (5.9 GB, only ~280 MB left) · 28 → **7.4** (5.5 GB) · 26 → 6.8 |
| 14B | Vulkan | 4.5 tok/s (4.1 GB) | 28 → **7.0** (5.4 GB) |

- Auto-fit keeps a 1 GiB margin per device and sizes the KV cache for 4 slots, so it leaves 1–1.5 GB of VRAM unused.
- At the same context, the best `-ngl` that fits gives 2.1× (8B) and 1.5× (14B) faster decode.
- **Decision (b): attune does its own split**, the "own split model" approach in the design: choose `n_gpu_layers`, pass `--fit off -np 1`, and keep a VRAM safety margin.
  - The 14B run at 30 layers left only about 280 MB free. A margin of about 512 MiB above the desktop's own use picks 28 layers there: 7.4 tok/s, 1.5× auto-fit.
- Decode speed versus layers on the GPU is close to linear in bytes (8B: 22.2 → 34.6 tok/s from 32 → 37 layers). That supports the planned `t ≈ bytes_gpu/BW_vram + bytes_cpu/BW_ram` model.

**Full offload compared with the CPU** (4B: 61 vs 12.6 tok/s; 8B: 34.6 vs 6.5): 4.9–5.3× decode and 25–35× prefill.

### Proof rerun 2026-11-29 (post-#150)

This rerun re-validates M7 after two fixes: #150 makes `tune` offload the
output layer too (`-ngl n_layers + 1`, so the split denominator is
`n_layers + 1`), and #151 sizes the KV cache by attention layers for hybrid
models. Dense models must reproduce the M7 numbers within run noise, and the
`-ngl` change must show up as a decode win, not a regression.

**Conditions:** Windows 11, Core 5 210H, RTX 4050 Laptop 6 GB (driver 561.00),
15.6 GB RAM, AC power, Balanced plan, Edge/Claude/agent sessions open but idle
(CPU 8–17%). llama.cpp b11804 (`c7fc50941`), Vulkan with `-dev Vulkan1`;
attune `5657a62` (0.7.1 code; #152 after it is docs-only). Recorded runs had
5.8–8.9 GB RAM and 5.8–5.9 GB VRAM free at 52 °C. An earlier pass started at
3.3–3.9 GB RAM free and read 10.4 tok/s CPU / 53.9 tok/s GPU; those numbers
were discarded and re-run once the machine was quiet. That is why a 4 GB
free-RAM guard matters: the same `llama-bench` command moved 56.4 → 59.2 tok/s
between the two states.

**Ground truth:** `llama-bench -p 512 -n 128 -r 5 -fa on -dev Vulkan1` with
`-ngl 99` (4B/8B full offload), `-ngl 30` (attune's 14B split, 30/49), or
`-ngl 0 -t 8` (CPU). TTFT is `512 / pp512`. Predictions are the config
`tune --device gpu` exports (or `estimate` for the CPU row) from the same
session; probe bandwidth (32.7–36.5 GB/s) moves decode a few percent.

**Table 1. Uncalibrated prediction vs `llama-bench`**

| Model | Offload | Predicted decode | Measured decode | Error | Predicted TTFT | Measured TTFT | Error |
|---|---|---|---|---|---|---|---|
| Qwen3 4B Q4_K_M | 37/37 | 63.2 | 59.15 ± 0.77 | +6.8% | 274.6 ms | 258.8 ms | +6.1% |
| Qwen3 8B Q4_K_M | 37/37 | 30.7 | 33.47 ± 0.19 | −8.2% | 559.2 ms | 476.3 ms | +17.4% |
| Qwen2.5 14B Q4_K_M | 30/49 | 7.6 | 7.84 ± 0.10 | −3.1% | 1298.7 ms | 1481.9 ms | −12.4% |
| Qwen3 4B, CPU (`-t 8`) | 0/37 | 12.65 | 11.49 ± 1.00 | +10.1% | 6538 ms | 6464 ms | +1.1% |

Decode error is inside M3's uncalibrated (< 25%) bar in every row. The
8B prefill is the weak spot (+17.4%); the other three are +6.1%, −12.4% and
+1.1%. The 14B row is the profile attune actually picks (f16 KV, ctx 2048):
`tune` also ranks 31/49 with q8_0 KV slightly higher on predicted decode
(7.9 vs 7.6), but the balanced objective prefers f16 KV.

**Table 2. attune's own e2e and calibration** (`bench --device gpu`, llama-cli)

| Model | e2e runs (decode tok/s) | Median | Fit run | η_mem | η_comp | Held-out decode error | Held-out TTFT error |
|---|---|---|---|---|---|---|---|
| 4B | 53.89, 52.45, 53.48, 53.13, 52.92 | 53.13 | run 1 | 1.034 | 0.784 | +1.4% (+0.8% to +2.8%) | +15.8% (+1.9% to +18.6%) |
| 8B | 30.12, 31.10, 31.44, 31.22 | 31.22 | run 1 | 1.016 | 0.964 | −3.5% (−4.2% to −3.2%) | +14.5% (+13.6% to +16.2%) |

The e2e path is 7–10% below `llama-bench`, as in M3/M7 (llama-cli vs
llama-bench). Decode calibration is tight; TTFT sits at the M3 bar because the
fit run was the slowest of its set in both cases (350 vs 296–344 ms across five
4B runs; 580 vs 499–511 ms across four 8B runs). Fitting on a warm run (run 3)
instead puts the 4B at
−6.7% (−14.1% to +1.9%) and the 8B at −2.3% (−14.0% to −1.5%) on TTFT; η_mem is
unchanged (1.034 / 1.016), so the drift is GPU clock warm-up, not the model.
CPU 4B e2e: 12.52 tok/s and 5903.8 ms TTFT; calibrated against that run the
CPU path gives η_mem 0.89, η_comp 1.12.

**Table 3. #150: the output layer on the GPU**

| Model | `-ngl 36` (output on CPU) | `-ngl 99` (output on GPU) | Gain |
|---|---|---|---|
| Qwen3 4B | 49.08 ± 1.23 | 59.15 ± 0.77 | +20.5% |
| Qwen3 8B | 27.18 ± 0.29 | 33.47 ± 0.19 | +23.1% |

This is the change attune now exports (37/37, 36 blocks plus the output layer,
instead of 36/36), and it is a decode win, not a regression.

**Table 4. Parity with the M7 spike**

| Model | M7 (2026-11-28) | This rerun | Δ |
|---|---|---|---|
| Qwen3 4B full | 61.5 | 59.15 | −3.8% |
| Qwen3 8B full | 34.6 | 33.47 | −3.3% |
| Qwen2.5 14B split | 7.2 (29/48) | 7.84 (30/49) | +8.9% |
| Qwen3 4B CPU | 12.6 | 11.49 | −8.8% (M4 range 10.7–11.4) |

Dense estimates are unchanged by #151 (4B 63.2 and 8B 30.7 as in M7; the 14B
moves 7.0 → 7.6 because the chosen split grew from 29 to 30 of 49 layers). The
3–4% GPU deltas are session noise — `llama-bench`'s own spread is 0.2–1.2, and
the same 4B command read 56.4 and 59.2 tok/s in the two memory states above.
The CPU number is inside the M4 10.7–11.4 range. No regression is
attributable to #150 or #151.

**14B split against llama.cpp auto-fit:** auto-fit (`llama-server` defaults,
`-ngl auto --fit on`, 4 slots, 1024-token slots after fit) measured
4.91 tok/s; attune's 30/49 profile measured 7.84 tok/s, **1.60×**. M7 was
4.9 vs 7.2–7.4, 1.5×.

Raw per-run JSON/logs are kept outside the repo.

## Prediction honesty rerun (2026-11-29)

After the split model and post-0.7.1 fixes, `bench --device gpu` on the
reference machine (Core 5 210H, RTX 4050 Laptop 6 GB, Vulkan b11804) ran
Qwen3 4B Q4_K_M three ways: the existing `llama-cli` e2e, a direct
`llama-bench -p 512`, and a served `llama-server` completion on an ephemeral
loopback port (464-461 prompt / 128 gen tokens, ctx 2048):

| Path | Decode tok/s | Prefill tok/s | TTFT ms |
|---|---|---|---|
| `llama-cli` e2e (TTFT-derived prefill) | 52.9 | 1545 | 300.3 |
| `llama-bench -p 512` | - | 1929 | - |
| `llama-server` completion | 53.2 | 1483 | 310.8 |

The server and cli decode agree within 0.5% here (the #142 2x gap was a
CPU-serve issue), so `eta_gpu` now calibrates from the server number
(`53.2 x 2.497 GB = 132.7 GB/s`, eta 0.69 of 192) with cli as fallback.

The verbose log reported `compute buffer size = 79 MiB` at ctx 2048, much
below the documented fallback (`150 MiB + 0.05 MiB/token` = 252 MiB). The
bench stores that measured value and `tune --verbose` prints the resulting
margin per config, e.g. `ctx 4096 37/37 layers: 6.21 - 2.98 = +2.69 GB`.
Measured prefill is `2 x 4.022e9 x 1929 / 1e12 = 15.5 TFLOP/s`, replacing
the 15 TFLOP/s constant for GPU TTFT in `tune` and `estimate`.

`estimate --model Qwen3-4B-Q4_K_M.gguf --device gpu --bench-json <bench>`
then predicts 63.2 tok/s and a 265.5 ms TTFT with the measured 15.5 TFLOP/s
and 79 MiB buffer, and reports the margin instead of a bare fit flag.

## Pin re-validation b11804 → b12845 (2026-11-29)

llama.cpp b11804 is re-pinned to **b12845** (build 12845, commit `b80ec40d0`,
2026-11-29) so `inkling2_loop` GGUFs load: the loop-slot fix landed in b12611
(#32704), and b12845 is the newest release whose six Windows/Linux asset
patterns all exist. All eight pinned archives were downloaded and their
SHA-256 matched the release API digest (Windows CPU 25,413,690 B, Vulkan
39,399,649 B, CUDA 371,650,106 B + cudart 391,443,627 B; Linux CPU 23,590,777 B,
Vulkan 37,393,784 B, CUDA 227,455,911 B + cudart 594,379,775 B).

**Conditions:** Windows 11, Core 5 210H, RTX 4050 Laptop 6 GB (driver 561.00),
15.6 GB RAM, AC power, Balanced plan. Quiet guard: 5.4–6.5 GB RAM available and
5.9 GB VRAM free before each run; GPU 50–63 °C. llama.cpp b12845
(`b80ec40d0`), Vulkan with `-dev Vulkan1`; attune stack `da59de1` (the dense
estimate path is unchanged by this stack, so the v0.7.1 predictions still
apply).

**Ground truth:** `llama-bench -p 512 -n 128 -r 5 -fa on -dev Vulkan1` with
`-ngl 99` (4B/8B full offload), `-ngl 30` (attune's 14B split, 30/49), or
`-ngl 0 -t 8` (CPU). TTFT is `512 / pp512`.

**Table 1. Uncalibrated prediction vs b12845**

| Model | Offload | Predicted decode | Measured decode | Error | Predicted TTFT | Measured TTFT | Error |
|---|---|---|---|---|---|---|---|
| Qwen3 4B Q4_K_M | 37/37 | 63.2 | 61.62 ± 1.45 | +2.6% | 274.6 ms | 252.9 ms | +8.6% |
| Qwen3 8B Q4_K_M | 37/37 | 30.7 | 35.42 ± 0.61 | −13.3% | 559.2 ms | 494.9 ms | +13.0% |
| Qwen2.5 14B Q4_K_M | 30/49 | 7.6 | 7.45 ± 0.50 | +2.0% | 1298.7 ms | 1518.8 ms | −14.5% |
| Qwen3 4B, CPU (`-t 8`) | 0/37 | 12.65 | 13.67 ± 0.08 | −7.5% | 6538 ms | 6418 ms | +1.9% |

Every decode row is inside M3's uncalibrated (< 25%) bar and every TTFT row is
inside ±15%. No band broke.

**Table 2. Parity with the 2026-11-29 post-#150 rerun (b11804)**

| Model | b11804 | b12845 | Δ |
|---|---|---|---|
| Qwen3 4B full | 59.15 | 61.62 | +4.2% |
| Qwen3 8B full | 33.47 | 35.42 | +5.8% |
| Qwen2.5 14B split (30/49) | 7.84 | 7.45 | −5.0% |
| Qwen3 4B CPU | 11.49 | 13.67 | +19.0% |

The 4B/8B/14B moves are inside the session spread seen between the M7 and
post-#150 reruns. The CPU 4B is a real build/session win over the old
10.7–11.4 range, not a regression; the CPU-only build was used (no GPU backend
loaded).

**14B split against llama.cpp auto-fit:** auto-fit (`llama-server` defaults,
`-ngl auto --fit on`, 4 slots, 4096-token slots on b12845) measured
**4.96 tok/s**; attune's 30/49 profile measured 7.45 tok/s, **1.50×** (the
post-#150 rerun was 1.60×). The relative win holds.

Raw per-run JSON/logs are kept outside the repo.