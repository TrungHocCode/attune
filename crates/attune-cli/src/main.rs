//! attune CLI — thin wrapper (no logic here, per AGENTS.md §1).

mod commands;

use anyhow::Result;
use clap::Parser;

#[derive(Parser)]
#[command(
    name = "attune",
    version,
    about = "Tune LLM inference to your hardware"
)]
struct Cli {
    #[command(subcommand)]
    command: commands::Command,
}

fn main() -> Result<()> {
    // Unoptimized builds of the clap parser for this many subcommands overflow
    // Windows' 1 MiB main-thread stack, so run on a thread with room to spare.
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(|| commands::dispatch(Cli::parse().command))?
        .join()
        .map_err(|_| anyhow::anyhow!("attune stopped unexpectedly"))?
}
