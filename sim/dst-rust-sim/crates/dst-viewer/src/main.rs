//! `dst-viewer` CLI: local loopback HTTP/1.1 HTML5 replay viewer, optional local KTEX BC3
//! texture extractor, and replay first-divergence diff tool.

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use dst_replay::{diff_replays, DiffOpts, ReplayReader};
use dst_viewer::{
    compact_telemetry_dir, convert_trace_to_dstreplay, extract_anim_sheets, extract_dst_assets,
    ViewerConfig, ViewerServer,
};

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
        /// Explicit primary RL telemetry JSONL (default: <stem>.rl.jsonl.zst / .gz / .rl.jsonl).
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
        /// Also extract multi-frame 2.5D animated sprite sheets into `<out>/anim_sheets/`.
        #[arg(long)]
        anim_sheets: bool,
        /// Extract ONLY `<out>/anim_sheets/` without re-extracting static tiles/icons.
        #[arg(long)]
        anim_sheets_only: bool,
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
    /// Convert a live DST `.jsonl` (or `.jsonl.gz`/`.jsonl.zst`) trace into a canonical zstd-3 `.dstreplay`.
    Convert {
        /// Input live trace path (`.jsonl`, `.jsonl.gz`, `.jsonl.zst`, or legacy `.json`).
        #[arg(long = "in")]
        input: PathBuf,
        /// Output `.dstreplay` path (`DSTRPL01` v2).
        #[arg(long = "out")]
        output: PathBuf,
    },
    /// Compact uncompressed `.rl.jsonl` sidecars inside a directory to verified v2 `.rl.jsonl.zst`.
    Compact {
        /// Directory to scan recursively for regular `*.rl.jsonl` sidecars.
        #[arg(long)]
        dir: PathBuf,
        /// Delete original `.rl.jsonl` files only after atomic write & round-trip verification succeed.
        #[arg(long)]
        delete_raw: bool,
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
        Command::ExtractAssets {
            dst_dir,
            out,
            anim_sheets,
            anim_sheets_only,
        } => {
            if !anim_sheets_only {
                match extract_dst_assets(&dst_dir, &out) {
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
                    }
                    Err(e) => {
                        eprintln!("extract-assets failed: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            if anim_sheets || anim_sheets_only {
                match extract_anim_sheets(&dst_dir, &out) {
                    Ok(sheet_manifest) => {
                        let total_frames: u32 =
                            sheet_manifest.sheets.values().map(|s| s.total_frames).sum();
                        eprintln!(
                            "extracted {} animated sprite sheets ({} total frames) -> {}",
                            sheet_manifest.sheets.len(),
                            total_frames,
                            out.join("anim_sheets").display()
                        );
                    }
                    Err(e) => {
                        eprintln!("extract-assets --anim-sheets failed: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            ExitCode::SUCCESS
        }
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
        Command::Convert { input, output } => match convert_trace_to_dstreplay(&input, &output) {
            Ok(rep) => {
                let ratio = if rep.output_bytes > 0 {
                    rep.input_bytes as f64 / rep.output_bytes as f64
                } else {
                    0.0
                };
                println!(
                    "converted {} -> {} ({} frames): {} B -> {} B ({:.1}x)",
                    input.display(),
                    output.display(),
                    rep.total_ticks,
                    rep.input_bytes,
                    rep.output_bytes,
                    ratio,
                );
                if let (Some(sc), Some(sc_b)) = (rep.sidecar_path, rep.sidecar_bytes) {
                    println!("  companion telemetry: {} ({} B)", sc.display(), sc_b);
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("convert failed: {e}");
                ExitCode::FAILURE
            }
        },
        Command::Compact { dir, delete_raw } => match compact_telemetry_dir(&dir, delete_raw) {
            Ok(rep) => {
                for f in &rep.files {
                    let ratio = if f.zst_bytes > 0 {
                        f.raw_bytes as f64 / f.zst_bytes as f64
                    } else {
                        0.0
                    };
                    println!(
                        "{} -> {} ({} steps): {} B -> {} B ({:.1}x){}",
                        f.raw_path.display(),
                        f.zst_path.display(),
                        f.steps,
                        f.raw_bytes,
                        f.zst_bytes,
                        ratio,
                        if f.deleted_raw { " [deleted raw]" } else { "" },
                    );
                }
                let total_ratio = if rep.total_zst_bytes > 0 {
                    rep.total_raw_bytes as f64 / rep.total_zst_bytes as f64
                } else {
                    0.0
                };
                println!(
                    "compacted {} file(s): {} B -> {} B ({:.1}x, saved {} B)",
                    rep.files.len(),
                    rep.total_raw_bytes,
                    rep.total_zst_bytes,
                    total_ratio,
                    rep.total_raw_bytes.saturating_sub(rep.total_zst_bytes),
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("compact failed: {e}");
                ExitCode::FAILURE
            }
        },
    }
}
