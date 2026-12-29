fn main() {
    #[cfg(feature = "bullet3")]
    {
        use std::path::Path;
        println!("cargo:rerun-if-changed=cpp/bullet_bridge.cpp");
        dst_bullet3_src::compile_unity("dst_bullet3", &[Path::new("cpp/bullet_bridge.cpp")]);
    }
}
