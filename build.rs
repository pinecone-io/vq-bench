use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=TIEREDQ_ROOT");
    println!("cargo:rerun-if-changed=native/tieredq.cpp");
    if env::var_os("CARGO_FEATURE_TIEREDQ").is_none() { return; }
    let root = PathBuf::from(env::var_os("TIEREDQ_ROOT").expect("set TIEREDQ_ROOT to a TieredQ checkout"));
    println!("cargo:rerun-if-changed={}", root.join("src").display());
    println!("cargo:rerun-if-changed={}", root.join("include").display());
    cc::Build::new().cpp(true).std("c++20").include(root.join("include"))
        .flag("-O3").flag("-fopenmp").flag("-ffp-contract=off")
        .file(root.join("src/tieredq.cpp")).file("native/tieredq.cpp").compile("tieredq_bridge");
    println!("cargo:rustc-link-lib=openblas");
    println!("cargo:rustc-link-lib=gomp");
    println!("cargo:rustc-link-lib=dl");
}
