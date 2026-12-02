use std::{env, ffi::OsStr, path::Path, process::Command};

pub(super) fn compile(hipcc: &OsStr, out: &Path, targets: &[String], rocm_lib: Option<&Path>) {
    let root = Path::new("src/draft/native");
    let vendor = root.join("vendor/nib");
    println!("cargo:rerun-if-changed={}", root.display());
    println!("cargo:rerun-if-env-changed=AR");
    assert!(
        !targets.is_empty(),
        "draft build requires at least one ROCm offload target"
    );
    let offload_args: Vec<String> = targets
        .iter()
        .map(|target| format!("--offload-arch={target}"))
        .collect();
    let archive = out.join("libinkling_native_draft.a");
    let mut objects = Vec::new();
    for source in [
        root.join("bridge.hip"),
        vendor.join("dspark_mtp.cpp"),
        vendor.join("dflash2_mtp.cpp"),
        vendor.join("kernels_dspark_mtp.hip"),
        vendor.join("kernels_dflash2_mtp.hip"),
        vendor.join("kernels_step7j_fdot2.hip"),
        vendor.join("repack_k.hip"),
    ] {
        let object = out.join(source.file_name().unwrap()).with_extension("o");
        let status = Command::new(hipcc)
            .args(&offload_args)
            .args([
                "-mno-wavefrontsize64",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-ffunction-sections",
                "-fdata-sections",
                "-fvisibility=hidden",
                "-Werror",
                "-I",
            ])
            .arg(&vendor)
            .args(["-c", "-x", "hip"])
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .unwrap_or_else(|error| panic!("could not run {hipcc:?}: {error}"));
        assert!(
            status.success(),
            "HIP draft compilation failed for {}",
            source.display()
        );
        objects.push(object);
    }
    let ar = env::var_os("AR").unwrap_or_else(|| "ar".into());
    let status = Command::new(&ar)
        .arg("crs")
        .arg(&archive)
        .args(objects)
        .status()
        .unwrap_or_else(|error| panic!("could not run {ar:?}: {error}"));
    assert!(status.success(), "could not archive the native draft");
    println!("cargo:rustc-link-search=native={}", out.display());
    if let Some(lib) = rocm_lib {
        println!("cargo:rustc-link-search=native={}", lib.display());
    }
    println!("cargo:rustc-link-lib=static=inkling_native_draft");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

pub(super) fn compile_cuda(nvcc: &OsStr, gencodes: &[String], out: &Path) {
    let root = Path::new("src/draft/native");
    let vendor = root.join("vendor/nib");
    println!("cargo:rerun-if-changed={}", root.display());
    println!("cargo:rerun-if-env-changed=AR");
    let archive = out.join("libinkling_native_draft.a");
    let mut objects = Vec::new();
    for source in [
        root.join("bridge.hip"),
        vendor.join("dspark_mtp.cpp"),
        vendor.join("dflash2_mtp.cpp"),
        vendor.join("kernels_dspark_mtp.hip"),
        vendor.join("kernels_dflash2_mtp.hip"),
    ] {
        let object = out.join(source.file_name().unwrap()).with_extension("o");
        let status = Command::new(nvcc)
            .args(gencodes)
            .args([
                "-x",
                "cu",
                "-DINK_CUDA_DRAFT",
                "-std=c++17",
                "-O3",
                "-Xcompiler=-fPIC,-ffunction-sections,-fdata-sections,-fvisibility=hidden",
                "-I",
            ])
            .arg(&vendor)
            .arg("-c")
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .unwrap_or_else(|error| panic!("could not run {nvcc:?}: {error}"));
        assert!(
            status.success(),
            "CUDA draft compilation failed for {}",
            source.display()
        );
        objects.push(object);
    }
    let ar = env::var_os("AR").unwrap_or_else(|| "ar".into());
    let status = Command::new(&ar)
        .arg("crs")
        .arg(&archive)
        .args(objects)
        .status()
        .unwrap_or_else(|error| panic!("could not run {ar:?}: {error}"));
    assert!(status.success(), "could not archive the CUDA native draft");
    println!("cargo:rustc-link-search=native={}", out.display());
    let nvcc_path = Path::new(nvcc);
    let resolved = if nvcc_path.components().count() > 1 {
        Some(nvcc_path.to_path_buf())
    } else {
        env::var_os("PATH").and_then(|paths| {
            env::split_paths(&paths)
                .map(|dir| dir.join(nvcc_path))
                .find(|candidate| candidate.is_file())
        })
    };
    if let Some(cuda_root) = resolved.as_deref().and_then(Path::parent).and_then(Path::parent) {
        for sub in ["lib64", "lib"] {
            let lib_dir = cuda_root.join(sub);
            if lib_dir.join("libcudart.so").exists() {
                println!("cargo:rustc-link-search=native={}", lib_dir.display());
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
            }
        }
    }
    println!("cargo:rustc-link-lib=static=inkling_native_draft");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
