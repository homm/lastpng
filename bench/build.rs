use std::{env, fs, path::Path};

fn main() {
    println!("cargo:rerun-if-changed=Cargo.lock");
    let manifest = env::var("CARGO_MANIFEST_DIR").unwrap();
    println!("cargo:rerun-if-env-changed=LASTPNG_BENCH_BIN");
    let bin = env::var_os("LASTPNG_BENCH_BIN")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new(&manifest).join(".build/bin"));
    let ng = bin.parent().unwrap().join("ng/lib");
    let path = if env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos" {
        ng.join("libz-bench.dylib")
    } else {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", ng.display());
        ng.join("libz-bench.so")
    };
    assert!(
        path.is_file(),
        "Missing {}. Run bash bench/build/build-png.sh first.",
        path.display()
    );
    println!("cargo:rerun-if-changed={}", path.display());
    println!("cargo:rustc-link-arg={}", path.display());
    let lock = fs::read_to_string(Path::new(&manifest).join("Cargo.lock")).unwrap();
    for (package, variable) in [
        ("png", "BENCH_PNG_VERSION"),
        ("oxipng", "BENCH_OXIPNG_VERSION"),
        ("lastpng", "BENCH_LASTPNG_VERSION"),
        ("jixel", "BENCH_JIXEL_VERSION"),
    ] {
        let name = format!("name = \"{package}\"");
        let entries: Vec<_> = lock
            .split("[[package]]")
            .filter(|entry| entry.lines().any(|line| line == name))
            .collect();
        assert_eq!(entries.len(), 1, "expected one locked version of {package}");
        let version = entries[0]
            .lines()
            .find_map(|line| line.strip_prefix("version = \"")?.strip_suffix('"'))
            .unwrap();
        println!("cargo:rustc-env={variable}={version}");
    }
}
