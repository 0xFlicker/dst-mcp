fn main() {
    #[cfg(feature = "bullet3")]
    {
        let _inc = dst_bullet3_src::include_dir();
        // Stage 1 builder wires `dst_bullet3_src::compile_unity("dst_bullet3", &[Path::new("src/bullet_ffi.cpp")])`.
    }
}
