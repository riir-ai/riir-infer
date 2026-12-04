//! Swift runtime rpath for this crate's own test and example binaries.
//!
//! `foundation-models` links `libswift_Concurrency`, which lives in the
//! dyld shared cache under `/usr/lib/swift`. Its build script emits the
//! rpath with `cargo:rustc-link-arg`, and cargo does NOT forward a
//! dependency's link args to downstream binaries, so without this every
//! binary dies at load with "Library not loaded: @rpath/libswift_Concurrency".
//!
//! The same rule applies one level up: a consumer that builds its own
//! binary with `apple-fm` on needs the same line in its own build script
//! (see the crate docs).
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let macos = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos");
    let live = std::env::var_os("CARGO_FEATURE_APPLE_FM").is_some();
    if macos && live {
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
    }
}
