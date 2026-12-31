# sglang-rs

## 项目简介

用 Rust 重写 SGLang，并针对 **NVIDIA H20 单卡运行 Qwen3.8-27B-FP8** 特殊优化，支持多用户并发、连续批处理、Radix Cache 和 Responses API。

Rust 负责请求调度、权重加载、缓存管理和 CUDA Graph 回放。C++ 使用 CUDA Tile C++ 和 DeepGEMM 执行模型前向计算。

## 如何编译

在 Linux x86-64 上准备 Rust 稳定版、G++、libclang 和完整的 CUDA Toolkit。实测环境为 GCC 11.4、CUDA 13.4.92，编译时不需要 GPU。

默认启用 DeepGEMM。可从 `sglang-kernel==0.4.1` 的 Linux x86-64 wheel 中解压 `deep_gemm/include`，该目录应包含 `deep_gemm/`、`cute/` 和 `cutlass/`。

在项目根目录执行，按实际安装位置替换路径：

```bash
export CUDA_TOOLKIT_PATH=/usr/local/cuda-13.4
export DEEPGEMM_INCLUDE=/opt/deep_gemm/include
cargo build --release --locked
```

可执行文件为 `target/release/sglang-rs`。如只使用 CUDA Tile C++，可省略 `DEEPGEMM_INCLUDE`，改用 `cargo build --release --locked --no-default-features`。

## 与 SGLang 的性能对比

在单张 NVIDIA H20 上运行 Qwen3.8-27B-FP8，默认构建的 sglang-rs 在 **Batch Size 1–256 的全部 256 个测试点**上，解码吞吐均高于 SGLang 0.5.10.post1。各批次的吞吐提升中位数为 **7.81%**，范围为 **3.85%–54.52%**。

| Batch Size | SGLang（tokens/s） | sglang-rs（tokens/s） | 吞吐提升 |
| ---: | ---: | ---: | ---: |
| 1 | 58.15 | 87.41 | +50.32% |
| 8 | 438.69 | 677.88 | +54.52% |
| 16 | 828.71 | 1201.77 | +45.02% |
| 32 | 1491.24 | 1840.96 | +23.45% |
| 64 | 2446.95 | 2610.39 | +6.68% |
| 128 | 2742.36 | 2970.56 | +8.32% |
| 192 | 2452.79 | 2884.04 | +17.58% |
| 256 | 2912.86 | 3032.98 | +4.12% |

每个批次各测一轮，每条请求输入 128 个 token，预热 16 步后计时 128 步贪心解码。表中为整个批次的总吞吐，不含预填充、CUDA Graph 捕获和 HTTP 开销。SGLang 基线修正了该模型的 FP8 权重忽略列表，以正确加载稠密层的量化缩放因子。
