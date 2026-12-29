//! Build-time helper for compiling the vendored zlib-licensed Bullet3 core subset
//! (`LinearMath` + `BulletCollision` + `BulletDynamics`) via its 3 upstream unity files
//! with zero CMake dependency.

use std::path::{Path, PathBuf};

/// Absolute path to the vendored Bullet3 `src/` include root.
pub fn include_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("bullet3/src")
}

fn emit_rerun_recursive(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            emit_rerun_recursive(&path);
        } else {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

/// Compiles the 3 Bullet3 core unity files plus caller-supplied C++ FFI shim files
/// into a single static C++17 archive (`lib<out_lib_name>.a`) via the `cc` crate.
pub fn compile_unity(out_lib_name: &str, extra_cpp_files: &[&Path]) {
    let src = include_dir();
    emit_rerun_recursive(&src);
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .opt_level(3)
        .warnings(false)
        .include(&src)
        .define("BT_NO_SIMD_OPERATOR_OVERLOADS", None)
        .define("BT_NO_PROFILE", "1")
        .define("BT_THREADSAFE", "1")
        .file(src.join("btLinearMathAll.cpp"))
        .file(src.join("btBulletCollisionAll.cpp"))
        .file(src.join("btBulletDynamicsAll.cpp"))
        .flag_if_supported("-std=c++17");

    for file in extra_cpp_files {
        build.file(file);
    }

    build.compile(out_lib_name);
}
