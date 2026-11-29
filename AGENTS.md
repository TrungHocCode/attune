# AGENTS.md — Rules for AI Agents working on Attune

> Tagline: *Tune LLM inference to your hardware*
> Stack: Rust workspace + clap CLI + llama.cpp backend. Linux/Windows first, macOS later.

## 1. Repo Structure (must follow `attune-plan.md` §7)

```
Cargo.toml (workspace)
crates/
  attune-hal/       # detect CPU/SIMD/cache/RAM/NUMA/GPU — no dependency on other attune crates
  attune-fetch/     # ~/.attune home dir, downloads (resume + SHA-256), archive unpack, llama.cpp install lookup — no dependency on other attune crates
  attune-bench/     # measure BW/FLOPS/e2e — depends only on attune-hal
  attune-estimate/  # roofline + calibrate + bottleneck — depends on attune-bench
  attune-tune/      # sweep + score — depends on estimate/bench
  attune-profile/   # schema/validate/migrate — depends on NOTHING (keep it pure)
  attune-backend/   # Backend trait + llama_subprocess, llama.cpp build choice (setup --gpu) and GPU device pick; uses hal + estimate
  attune-serve/     # launcher/health/proxy, chat client, profiles by name; uses tune for GPU fingerprints
  attune-cli/       # thin CLI, depends on all, no logic here
catalog/   # publishers allow-list + built-in snapshot of the model catalog
docs/ profiles/ models/ tests/ benches/
```

- New code MUST go into the correct crate per table above. CLI only parses args and calls library functions.
- `attune-profile` must stay dependency-free (only `serde`/`serde_json`/`thiserror`).

## 2. Build / Test / Lint (always run before commit)

```powershell
cargo test --workspace
cargo clippy --workspace -- -D warnings
cargo fmt --check
cargo run -p attune-cli -- detect
cargo audit   # when Cargo.lock changes; CI runs it on every PR
```

- Phase 0 acceptance: `cargo test` must be green on Linux + Windows.
- Core crates target >70% coverage, CI time <10min, binary <20MB.

## 3. Coding Rules

1. **Edition:** Rust stable, edition 2021. No nightly features.
2. **Errors:** libraries return `Result<T, E>` with `thiserror`; `attune-cli` uses `anyhow` for context. No `.unwrap()` in non-test code.
3. **Cross-platform first:** Linux (x86-64) + Windows (x86-64) must compile. Gate platform code with `#[cfg(target_os = ...)]`. Use `raw-cpuid`, `hwloc`, `sysinfo`. RAPL/`/sys/class/powercap` is Linux-only — fallback gracefully.
4. **No new deps without reason:** prefer std. Adding a crate requires 1-line justification in PR/commit.
5. **No Python.** Prototype in Rust directly (plan §6 decided Rust for perf/FFI/single-binary).
6. **Output:** `detect/bench/estimate/tune` must support `--json` (machine) + pretty table (human). JSON is the contract.
7. **Profile schema (§10):** versioned (`profile_version`). Never break compat — add `migrate.rs` instead. Validate: fingerprint match → warn+fallback, RAM check → suggest lower `n_ctx`/quant.

## 4. Phase Discipline (do NOT jump ahead)

Current phase: **post-M7 — no milestone in progress**. Next candidates are in ROADMAP "Later" plus open issues (e.g. #142); plan a design spec before starting one.
- M1 (detect), M2 (bench), M3 (estimate), M4 (tune), M5 (serve), M6 (recommend & downloads, plus `run`/`chat`/one-line install) and M7 (GPU, `--device`) are done and tagged v0.1.0–v0.7.0. M4's target was revised in #103 (no regression vs defaults + calibrated prediction within 15%).
- M6 designs: `docs/superpowers/specs/2026-11-26-recommend-design.md` and `docs/superpowers/specs/2026-11-27-friendly-design.md`.
- M7 design: `docs/superpowers/specs/2026-11-28-gpu-design.md` (results in ROADMAP M7).
- Each task must meet its Acceptance column in plan §8 before marking done.

**Phase-close checklist (mandatory when a milestone finishes):**
1. `ROADMAP.md`: flip milestone to ✅ with measured acceptance numbers + links to proving PRs/issues.
2. `README.md`: one-liner status + Quick start output still matches reality.
3. `CHANGELOG.md`: version entry complete; tag `v0.x.0` annotated and pushed.
4. `AGENTS.md`: advance “Current phase” above.
5. A milestone flips to ✅ only on **executed acceptance with posted numbers** — never on green tests alone (lesson from M2).
6. Installer one-liners (`README.md`, `install.ps1`/`install.sh` header comments) must
   point at the new tag, never `main` (supply-chain: unversioned `main` in a pipe-to-shell
   is remote code execution on every past user).

## 5. Math Reference (plan §14 — use these, don't invent)

- Decode (memory-bound): `tok/s ≈ Bandwidth / bytes_weights` (FP16=2B, INT8=1B, INT4=0.5B per param)
- Prefill (compute-bound): `time = 2 * params * n_tokens / FLOPS_peak`
- Roofline: `Perf = min(FLOPs_peak, AI * BW)`, `AI* = FLOPs_peak / BW`

## 6. What NOT to do

- Don't touch `models/` (gitignored test weights) or `profiles/` output in commits.
- Don't commit `target/`, `*.gguf`, local bench JSON.
- Don't rename binary/crate prefix (`attune`, `attune-*`).
- Don't add Desktop/Tauri code until M5 (serve) is complete.
- Don't `assert_eq!` on floats across a JSON roundtrip (serde's float backend does not guarantee bitwise round-trip — compare with tolerance). Same for any live-system value: tests reading clocks/CPU%/RAPL need headroom, never exact bounds.

## 7. Git Flow (strict — solo dev, chuẩn team)

**Branches:**
- `main` — luôn xanh (CI pass), PROTECTED, chỉ merge qua PR, KHÔNG push trực tiếp.
- `feat/<m1-detect-simd>` / `fix/<…>` / `chore/<…>` / `docs/<…>` — làm việc ở đây.
- `release/m1`, tag `v0.1.0`, `v0.2.0`… cho M1→M5.
- **Ngoại lệ bootstrap:** commit 1-2 đầu (dựng workspace/CI/skeleton, như `chore: init...`) được push thẳng lên `main` để dựng sườn. Từ commit 3 trở đi bắt buộc đi qua branch + PR (đã qua giai đoạn này — KHÔNG dùng ngoại lệ nữa).

**Workflow bắt buộc cho mọi task:**
1. `git checkout main; git pull; git checkout -b feat/<ten-ngan>`
2. Code theo §1-§5, chạy đủ 4 lệnh §2 (test + clippy + fmt + detect).
3. Commit theo Conventional Commits (xem dưới). 1 commit = 1 ý. ALL commit messages, PR titles and PR bodies MUST be in English (no Vietnamese).
4. `git push -u origin feat/<…>` → mở PR vào `main` → CI xanh → squash/merge → xóa branch.
5. Update `CHANGELOG.md` khi xong milestone.

**Commit style:**
- Format: `type(scope): subject` — ví dụ: `feat(hal): detect SIMD via raw-cpuid`, `fix(cli): handle zero RAM`, `chore: init CI`, `docs: update architecture`.
- Types cho phép: `feat|fix|chore|docs|refactor|test|perf|ci|build`.
- KHÔNG: `git push --force` lên `main`, commit `target/`, `*.gguf`, `profiles/*.json`, secret, `attune-plan.md` (đã gitignored — local only).
- Trước commit luôn chạy: `git status --short` + `git diff --stat` để soát file lọt (plan, secret).
- Issue/PR bodies: always write to a `.md` file first, then `--body-file` (inline `--body` eats newlines on PowerShell). Keep `oldString` edits surrounded by unique context lines.

**Release:**
- M1→M5 tag `v0.1.0`→`v0.5.0`, ghi `CHANGELOG.md`, binary <20MB.
- Crate versions are inherited from `[workspace.package]` — bump that single line to match the tag, never per-crate (so `attune --version` agrees with the release).

## 8. Open-Source Contribution (see CONTRIBUTING.md)

- External contributors: fork → branch → PR. Same 4 verify gates + English-only rule.
- `main` protection is enforced via the API:
  - A PR is required.
  - `check (ubuntu-latest)`, `check (windows-latest)` and `conventional-title` must pass.
  - The branch must be up to date with `main`, and review conversations must be resolved.
  - History stays linear (squash merges); force-push and deletion are blocked.
  - The rules apply to admins too.

  The `catalog` branch has a ruleset that blocks force-push and deletion.
- Supply chain:
  - CI has an `audit` job (`cargo audit`); keep it at 0 vulnerabilities.
  - Actions are pinned to commit SHAs with a version comment.
  - Workflows get `permissions: contents: read` unless they need more.
  - Dependabot opens weekly cargo and Actions PRs. Merge them one at a time (the branch must be up to date first). A major bump that breaks the build needs a code-fix PR, not a merge.
- Security reports go through `SECURITY.md` (private GitHub advisories), never public issues. A new download host or catalog publisher must be added to `HostPolicy` / `TRUSTED_PUBLISHERS` deliberately, with a test.
- Issue/PR templates live in `.github/`. Link issues (`Fixes #N`) in every PR.
- Writing bar: imitate issues/PRs #10–#14 (problem with evidence first, concrete proposal, verification output, reviewer-focus note). See CONTRIBUTING.md “Writing Quality Issues and PRs”. Never tick the CI checkbox without green checks.
