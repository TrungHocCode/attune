# Model catalog

- **`snapshot.json`** is the built-in catalog (`attune-catalog/1`), compiled into attune. It's used when there's no network and no cache. Refresh it at each release by copying `catalog.json` from the `catalog` branch.

**Not every publisher is listed.** `publishers.json` is a curated allow-list, so the
catalog (and `attune recommend`) only covers those orgs. A model from another org
still works through its explicit `org/model` Hugging Face id, e.g.
`attune estimate --model LiquidAI/LFM2-1.2B`, or with `--params`/`--arch`.
Adding a publisher is a deliberate supply-chain change: update `publishers.json`,
`TRUSTED_PUBLISHERS` in `registry.rs`, and the pinning test in the same PR.
- **`scores.json`** holds benchmark scores that publishers report (`attune-scores/1`): MMLU-Pro, GPQA Diamond, MATH-500 and IFEval, keyed by catalog model id. It is hand-curated and compiled into attune. The daily Action does not touch it. Every value links to the model card or tech report it was copied from. A `note` records the setup when needed (thinking mode, or MATH rather than MATH-500). A benchmark the publisher did not report is left out, never guessed. `cargo test -p attune-estimate scores` checks the file.
- **`publishers.json`** drives the daily GitHub Action (`.github/workflows/catalog.yml`), which regenerates `catalog.json` on the `catalog` branch. It holds:
  - `publishers` / `base_orgs`: the Hugging Face allow-list. It must match `TRUSTED_PUBLISHERS` in `crates/attune-estimate/src/model/registry.rs`, and a test enforces that.
  - `llama_cpp`: the pinned llama.cpp release and its assets per OS, arch and **variant**:
    - `cpu`: always installed.
    - `vulkan`: the default GPU build, installed by `setup --gpu auto` when an NVIDIA or AMD GPU is found.
    - `cuda12`: opt-in through `setup --gpu cuda`. It has two assets, the build plus cudart, and a `min_driver` field.

    Every asset is pinned by size and SHA-256 and must come from `github.com/ggml-org/llama.cpp/releases/download/`.
  - `max_params`, `quants` and `per_publisher_limit`: limits for the generator.
- **To bump llama.cpp**, edit the tag and every asset in `publishers.json`. Take the sizes and digests from `gh api repos/ggml-org/llama.cpp/releases/tags/<tag>`. Then copy the pin into `snapshot.json` and run `cargo test --workspace`.
