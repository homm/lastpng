fn main() {
    let root = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let native = root.join("native/row_deflate.c");
    let vendor = root.join("vendor/libdeflate");
    println!("cargo:rerun-if-changed={}", native.display());
    println!("cargo:rerun-if-changed={}", vendor.display());
    cc::Build::new()
        .file(native)
        .file(vendor.join("lib/adler32.c"))
        .file(vendor.join("lib/arm/cpu_features.c"))
        .file(vendor.join("lib/x86/cpu_features.c"))
        .define("libdeflate_adler32", "lastpng_adler32")
        .define("libdeflate_arm_cpu_features", "lastpng_arm_cpu_features")
        .define(
            "libdeflate_init_arm_cpu_features",
            "lastpng_init_arm_cpu_features",
        )
        .define("libdeflate_x86_cpu_features", "lastpng_x86_cpu_features")
        .define(
            "libdeflate_init_x86_cpu_features",
            "lastpng_init_x86_cpu_features",
        )
        .warnings(false)
        .compile("lastpng_row_deflate");
}
