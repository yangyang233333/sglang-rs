use std::{env, fs, path::PathBuf, process::Command};

// H20 plans: batch class, output, input, CTA rows/columns, stages, resident grid.
const PLANS: [[u32; 7]; 9] = [
    [64, 16384, 5120, 64, 112, 8, 74],
    [64, 14336, 5120, 64, 192, 5, 75],
    [64, 34816, 5120, 64, 112, 8, 78],
    [64, 5120, 6144, 64, 80, 10, 64],
    [128, 16384, 5120, 128, 112, 6, 74],
    [128, 14336, 5120, 128, 96, 6, 75],
    [128, 34816, 5120, 128, 112, 5, 78],
    [128, 5120, 6144, 64, 144, 6, 72],
    [128, 5120, 17408, 64, 144, 7, 72],
];

fn main() {
    println!("cargo:rerun-if-changed=native");
    for name in ["CUDA_TOOLKIT_PATH", "CUDA_HOME", "NVCC", "DEEPGEMM_INCLUDE"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let cuda = PathBuf::from(
        env::var_os("CUDA_TOOLKIT_PATH")
            .or_else(|| env::var_os("CUDA_HOME"))
            .unwrap_or_else(|| "/usr/local/cuda".into()),
    );
    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .unwrap_or_else(|| cuda.join("bin/nvcc"));
    let compiler = || {
        let mut cmd = Command::new(&nvcc);
        cmd.arg("-I")
            .arg(cuda.join("include"))
            .arg("-I")
            .arg(cuda.join("include/cccl"));
        cmd
    };
    let mut jobs = Vec::new();
    for name in ["projection", "pointwise", "attention", "recurrent"] {
        let mut cmd = compiler();
        cmd.args([
            "-std=c++20",
            "-arch=sm_90",
            "--tile-only",
            "--tilecubin",
            "--fmad=false",
        ])
        .arg(format!("native/{name}.cu"));
        jobs.push((name.to_string(), cmd));
    }
    let mut plans = String::new();
    if cfg!(feature = "deep-gemm") {
        let headers = PathBuf::from(
            env::var_os("DEEPGEMM_INCLUDE")
                .expect("set DEEPGEMM_INCLUDE to the DeepGEMM/CUTLASS include root"),
        );
        println!("cargo:rerun-if-changed={}", headers.display());
        for [batch, n, k, bm, bn, stages, grid] in PLANS {
            let name = format!("dg_{batch}_{n}_{k}");
            let swizzle = if bn % 64 == 0 {
                128
            } else if bn % 32 == 0 {
                64
            } else {
                32
            };
            let mut cmd = compiler();
            cmd.args([
                "-std=c++17",
                "-arch=sm_90a",
                "-cubin",
                "-O3",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
            ])
            .arg("-I")
            .arg(&headers)
            .arg("native/deep_gemm.cu");
            for (key, value) in [
                ("N", n),
                ("K", k),
                ("BM", bm),
                ("BN", bn),
                ("STAGES", stages),
                ("SWIZZLE", swizzle),
                ("GRID", grid),
            ] {
                cmd.arg(format!("-DDG_{key}={value}"));
            }
            plans.push_str(&format!(
                "{{{batch},{n},{k},{bm},{bn},{stages},{grid},{swizzle},image_{name}}},\n"
            ));
            jobs.push((name, cmd));
        }
    }
    // Embed the exact device images in the static library; no runtime compiler,
    // toolkit, cubin files, or Python environment is needed on the GPU host.
    let mut assembly = String::from(".section .note.GNU-stack,\"\",@progbits\n.section .rodata\n");
    let mut images = String::new();
    std::thread::scope(|scope| {
        for (name, mut cmd) in jobs {
            let path = output.join(format!("{name}.cubin"));
            assembly.push_str(&format!(".balign 64\n.global image_{name}\n.hidden image_{name}\nimage_{name}:\n.incbin \"{}\"\n", path.display()));
            images.push_str(&format!(
                "extern \"C\" const unsigned char image_{name}[];\n"
            ));
            scope.spawn(move || {
                let status = cmd.arg("-o").arg(path).status().expect("executing nvcc");
                assert!(status.success(), "failed to compile {name}");
            });
        }
    });
    fs::write(output.join("images.S"), assembly).unwrap();
    fs::write(output.join("images.h"), images).unwrap();
    fs::write(output.join("plans.inc"), plans).unwrap();
    bindgen::Builder::default()
        .header("native/operators.h")
        .allowlist_function("qwen_.*")
        .allowlist_type("Qwen.*")
        .generate()
        .expect("generating operator ABI")
        .write_to_file(output.join("operators.rs"))
        .unwrap();
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(cuda.join("include"))
        .include(&output)
        .file("native/operators.cpp")
        .file(output.join("images.S"))
        .compile("qwen_ops");
    println!("cargo:rustc-link-lib=dl");
}
