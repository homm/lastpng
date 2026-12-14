#[allow(clippy::print_stdout)] // Cargo reads build instructions from stdout.
fn main() {
    println!("cargo::rerun-if-changed=include/lastpng.h");
    if cfg!(feature = "c-api") && std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "linux" {
        let abi = include_str!("include/lastpng.h")
            .lines()
            .find_map(|line| line.strip_prefix("#define LASTPNG_ABI_VERSION "))
            .expect("missing LASTPNG_ABI_VERSION")
            .trim()
            .parse::<u32>()
            .expect("invalid LASTPNG_ABI_VERSION");
        println!("cargo::rustc-link-arg-cdylib=-Wl,-soname,liblastpng.so.{abi}");
    }
}
