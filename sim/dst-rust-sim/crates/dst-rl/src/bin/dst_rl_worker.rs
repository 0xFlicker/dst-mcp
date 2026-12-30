//! Private stdin/stdout protocol for an MpSimPool shard.
#[cfg(unix)]
fn main() -> std::process::ExitCode {
    dst_rl::mp_pool::worker_main()
}

#[cfg(not(unix))]
fn main() {
    eprintln!("dst-rl-worker requires Unix shared mappings");
    std::process::exit(1);
}
