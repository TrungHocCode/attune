# Chat context: tune a usable window, show it, and handle a full one

Status: approved 2026-12-01 ("oke do all").

## Problem

Chatting in the desktop app or `attune chat` stops after a few exchanges with a
context-size error. Every saved profile has `n_ctx: 2048` (about 1,500 words for the
whole conversation plus the reply), because tune's grid only tries `{2048, 4096}`. It
ranks them by predicted speed, and the smaller window always wins.

Qwen3-4B supports 256K tokens. On an RTX 4050 (6 GB), its Q4_K_M weights (2.5 GB) leave
room for about 8K–16K tokens of FP16 KV cache at about 0.15 GB per 1K tokens.

## Why speed should not choose `n_ctx`

Decode cost grows with the tokens actually in the cache, not with the allocated window.
So a larger `n_ctx` costs memory, not speed. The speed prediction already uses the filled
tokens (`kv_filled_tokens`). `n_ctx` is a capacity setting: choose it from memory,
after the speed knobs are chosen.

## Part 1 — tune: grow the window to what fits (attune-tune, CLI, GUI)

- New `attune_tune::grow_context(config, model, gpu, ram_free_bytes, ctx_max) -> u32`.
- It runs after ranking. All other choices stay fixed (quant, threads, batch, KV format,
  `n_gpu_layers`).
- It tries 4096, 8192, 16384 and 32768 in order. It returns the largest that is
  `<= min(ctx_max, CHAT_CTX_CAP = 32768)` and still fits.
  - **GPU, `n_gpu_layers > 0`:** the same layer count still fits VRAM, using the
    `max_gpu_layers` / `compute_buffer_bytes` / margin rules `gpu_configs` uses. It never
    lowers `n_gpu_layers` to make room.
  - **CPU:** weights + KV(`n_ctx`) + compute buffer stay within `ram_free_bytes`, minus a
    headroom of max(1 GiB, 15%). RAM is re-probed at serve, so the profile must not sit
    on the edge.
  - It never returns less than the config's `n_ctx`.
- Every place that saves a tuned profile applies it before export: `attune tune --save`,
  `attune run`'s auto-tune, and the GUI save.
- The profile's fallback stays half of the chosen window.
- `ctx_max` is the model's documented maximum when known (catalog / GGUF / HF config).
  Otherwise it is 32768.
- `tune --json` and the human table report the chosen window, e.g.
  `context 16384 tokens (fits; 2048 used for ranking)`.
- Existing profiles keep their window until re-tuned. Part 2 tells the user what to do.

Out of scope: a `--ctx` override for tune, KV quantisation chosen to buy context, and
changes to `recommend`.

## Part 2 — GUI: show usage and handle a full window (attune-gui, attune-serve chat)

- **Usage.**
  - `ChatStats` gains `context_tokens: u64` = `cache_n + prompt_n + predicted_n` from
    llama-server's final `timings`. `prompt_n` alone excludes the cached prefix.
  - The window size comes from the running profile's `load_config.n_ctx`, carried in
    `RunningModel`.
- **Meter.** Next to the composer, e.g. `1.6k / 2k tokens`.
  - Muted below 80%, `t.warning` from 80%, `t.danger` when full.
  - Semantics: Role::Status, label "Context 1.6 thousand of 2 thousand tokens".
- **Full.** Triggers:
  - llama-server rejects a request with a context-size error (`exceed_context_size_error`
    / "exceeds the available context size"), or
  - the last usage is `>= 95%`.

  A banner replaces the error: "This chat is longer than the model can remember
  (2k tokens)." It has three buttons:
  1. **New chat** — the existing new-chat action.
  2. **Continue, forget oldest** — the conversation gains a persisted `context_start`.
     - Messages before it stay on screen, dimmed, under the divider "Earlier messages are
       outside the model's memory".
     - Requests send only `messages[context_start..]`.
     - It drops whole user/assistant pairs from the start until the estimate is at most
       50% of `n_ctx`. The estimate uses recorded per-reply usage, or chars/4 when there
       is none.
     - The draft that failed is kept and can be re-sent.
  3. **Summarize and continue** — one non-streamed request to the same server:
     - The input is the in-memory messages (after forgetting the oldest, if needed to fit)
       plus "Summarize the conversation so far in under 200 words. Keep names, numbers,
       decisions and open questions."
     - The reply is stored as the conversation's persisted `summary`. `context_start`
       moves to the end.
     - Later requests send a system message "Summary of earlier conversation: …" before
       `messages[context_start..]`.
     - The summary is shown as a collapsible note. Cancel works like stopping a reply.
- **Old profiles.** When the window is 2048 or smaller, the banner adds: "Re-tune this
  profile to get a larger window."
- **History.** `context_start` and `summary` are persisted with
  `#[serde(default)]`, so older history files still load.

## Tests

- **tune:**
  - `grow_context` on a 6 GB GPU with Qwen3-4B Q4_K_M at full offload returns 16384
    (or the largest that fits by the formula; asserted from the same formula).
  - It never lowers `n_gpu_layers`.
  - CPU with 2 GB free returns the input `n_ctx`.
  - It caps at `ctx_max`.
- **chat:** `context_tokens` is parsed from `timings`.
- **GUI:**
  - The meter label and thresholds.
  - A context error produces the banner.
  - Forget oldest sets `context_start` and sends only the tail.
  - Summarize stores the summary and sends it as a system message.
  - History round-trips the new fields, and old files load.

## Acceptance

- Re-tuning Qwen3-4B-Instruct-2507 on the RTX 4050 gives `n_ctx >= 8192`, and it serves
  without spilling into shared memory (decode within 5% of the 2048 profile at the same
  prompt).
- In the GUI, a chat past the window shows the banner, and each of the three actions
  lets the chat continue.
