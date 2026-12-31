# sglang-rs

Target Qwen3.8-27B-FP8 on a single NVIDIA H20. Keep inference independent of
Python and PyTorch. Avoid generalizing to other models unless requested.

## Code boundaries

- Rust owns the Responses API, scheduling, weights, cache and CUDA graph replay.
- C++ owns forward execution and kernel selection in `native/operators.cpp`.
  Implement GPU operators in CUDA Tile C++ or DeepGEMM under `native/`.
- Change the C ABI in `native/operators.h` and its Rust wrapper in `src/ops.rs`.
  `build.rs` generates the bindings and embeds the kernels; do not edit generated files.
- Keep captured buffer addresses valid until graph destruction. Never advance
  KV, convolution or recurrent state for a request that is not in the batch.

## Build and check

Set `CUDA_TOOLKIT_PATH` and `DEEPGEMM_INCLUDE` as described in `README.md`.
From the repository root, run these checks for code changes:

```bash
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo build --release --locked
```

For operator or build changes, also check `--no-default-features` (Tile C++ only).
DeepGEMM is enabled by default.

## Validation

- For kernel changes, compare outputs and updated state against the previous
  build. Include short prompts, mixed lengths and non-power-of-two batches.
- For scheduling or cache changes, check concurrent requests and HBM/DRAM hits.
- Measure performance on an idle H20, one engine at a time. Match the model,
  batch sizes, context, warmup and timed steps. Report decode throughput
  separately from prefill and HTTP latency, and flag any regressions.
- Keep local reports and scratch scripts in `tmp/` and build artifacts in
  `target/`. Do not commit either directory. Keep `README.md` focused on the
  project overview, build instructions and performance versus SGLang.
