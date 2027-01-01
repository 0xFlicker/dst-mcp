//! `dst-viewer` CLI: local loopback HTTP/1.1 HTML5 replay viewer, optional local KTEX BC3
//! texture extractor, and replay first-divergence diff tool.

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use dst_replay::{diff_replays, DiffOpts, ReplayReader};
use dst_viewer::{extract_dst_assets, ViewerConfig, ViewerServer};

#[derive(Parser, Debug)]
#[command(
    name = "dst-viewer",
    version,
    about = "Zero-dependency local HTML5 replay viewer and KTEX BC3 extractor for dst-rust-sim"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Serve an interactive local HTML5 Canvas replay & diff viewer on 127.0.0.1:<port>.
    Serve {
        /// Path to primary `.dstreplay` (or legacy `.json`/`.jsonl`) replay file.
        #[arg(long, required_unless_present = "dir", conflicts_with = "dir")]
        replay: Option<PathBuf>,
        /// Browse regular .dstreplay files directly inside this directory.
        #[arg(long, conflicts_with_all = ["diff", "telemetry"])]
        dir: Option<PathBuf>,
        /// Explicit primary RL telemetry JSONL (default: <stem>.rl.jsonl).
        #[arg(long)]
        telemetry: Option<PathBuf>,
        /// Optional candidate replay for Split Diff / Ghost Diff comparison.
        #[arg(long)]
        diff: Option<PathBuf>,
        /// Loopback TCP port on 127.0.0.1 (default: 8770).
        #[arg(long, default_value_t = 8770)]
        port: u16,
        /// Optional local extracted texture directory (e.g. `.local/textures`).
        #[arg(long)]
        assets_dir: Option<PathBuf>,
    },
    /// Extract local DST Steam KTEX textures + XML atlases to PNGs (strictly into --out).
    ExtractAssets {
        /// Local DST installation `data/` or macOS `.app/Contents` directory (read-only).
        #[arg(long)]
        dst_dir: PathBuf,
        /// Output directory for extracted PNGs & manifest.json (use gitignored `.local/textures`).
        #[arg(long, default_value = ".local/textures")]
        out: PathBuf,
    },
    /// Compare two replays and print automated first-divergence report as JSON.
    Diff {
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        candidate: PathBuf,
        #[arg(long, default_value_t = 0.15)]
        pos_eps: f32,
        #[arg(long)]
        align_sim_t: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Serve {
            replay,
            dir,
            telemetry,
            diff,
            port,
            assets_dir,
        } => {
            let server = if let Some(root) = dir {
                ViewerServer::bind_gallery(root, port, assets_dir)
            } else {
                ViewerServer::bind_with_telemetry(
                    ViewerConfig {
                        replay_path: replay.expect("clap requires --replay or --dir"),
                        diff_path: diff,
                        port,
                        assets_dir,
                    },
                    telemetry,
                )
            };
            match server {
                Ok(server) => {
                    let addr = server.local_addr();
                    eprintln!("dst-viewer serving strictly on http://{addr}/");
                    if let Err(e) = server.run_blocking() {
                        eprintln!("dst-viewer server error: {e}");
                        return ExitCode::FAILURE;
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("failed to start dst-viewer: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::ExtractAssets { dst_dir, out } => match extract_dst_assets(&dst_dir, &out) {
            Ok(manifest) => {
                eprintln!(
                    "extracted {} tiles, {} entity icons, {} minimap icons, {} inventory icons, {} object poses -> {}",
                    manifest.tiles.len(),
                    manifest.entities.len(),
                    manifest.minimap.len(),
                    manifest.inventory.len(),
                    manifest.objects.len(),
                    out.display()
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("extract-assets failed: {e}");
                ExitCode::FAILURE
            }
        },
        Command::Diff {
            reference,
            candidate,
            pos_eps,
            align_sim_t,
        } => {
            let mut r_ref = match ReplayReader::open_any(&reference) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("failed to open reference {}: {e}", reference.display());
                    return ExitCode::FAILURE;
                }
            };
            let mut r_cand = match ReplayReader::open_any(&candidate) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("failed to open candidate {}: {e}", candidate.display());
                    return ExitCode::FAILURE;
                }
            };
            let opts = DiffOpts {
                pos_epsilon: pos_eps,
                align_by_sim_t: align_sim_t,
                ..DiffOpts::default()
            };
            match diff_replays(&mut r_ref, &mut r_cand, opts) {
                Ok(rep) => {
                    let json =
                        serde_json::to_string_pretty(&rep).unwrap_or_else(|_| rep.reason.clone());
                    let _ = writeln!(std::io::stdout(), "{json}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("diff failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}
