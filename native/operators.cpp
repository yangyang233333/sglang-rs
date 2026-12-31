#include "operators.h"
#include "images.h"
#include <cuda.h>
#include <dlfcn.h>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Use the same driver library as Rust. Build hosts need the headers but no
// installed driver, and the deployment does not link the CUDA runtime.
struct Driver {
    std::unique_ptr<void, int (*)(void*)> handle{dlopen("libcuda.so.1", RTLD_NOW), dlclose};

    template <class Function> Function resolve(const char* name) {
        if (!handle) throw std::runtime_error("cannot load libcuda.so.1");
        auto symbol = dlsym(handle.get(), name);
        if (!symbol) throw std::runtime_error(std::string("missing CUDA symbol: ") + name);
        return reinterpret_cast<Function>(symbol);
    }

#define DRIVER(fn) decltype(&::fn) fn = resolve<decltype(&::fn)>(#fn)
    DRIVER(cuGetErrorName);
    DRIVER(cuModuleLoadData);
    DRIVER(cuModuleUnload);
    DRIVER(cuModuleGetFunction);
    DRIVER(cuModuleGetFunctionCount);
    DRIVER(cuModuleEnumerateFunctions);
    DRIVER(cuFuncSetAttribute);
    DRIVER(cuTensorMapEncodeTiled);
    DRIVER(cuLaunchKernel);
#undef DRIVER

    void check(CUresult status, const char* operation) const {
        if (status == CUDA_SUCCESS) return;
        const char* name = nullptr;
        cuGetErrorName(status, &name);
        throw std::runtime_error(std::string(operation) + ": " + (name ? name : "CUDA error"));
    }
};

struct Module {
    const Driver& driver;
    CUmodule handle = nullptr;

    Module(const Driver& driver, const void* image) : driver(driver) {
        driver.check(driver.cuModuleLoadData(&handle, image), "loading cubin");
    }
    Module(const Module&) = delete;
    ~Module() { driver.cuModuleUnload(handle); }

    CUfunction get(const char* name) const {
        CUfunction function;
        driver.check(driver.cuModuleGetFunction(&function, handle, name), name);
        return function;
    }
};

using U32 = uint32_t;
using Address = uint64_t;
constexpr U32 hidden = 5120, intermediate = 17408, vocab = 248320;
constexpr U32 ceil_div(U32 value, U32 by) {
    return (value + by - 1) / by;
}

struct Spec {
    U32 batch, n, k, bm, bn, stages, grid, swizzle;
    const unsigned char* image;
};

struct Plan {
    Spec spec;
    Module module;
    CUfunction kernel;
    U32 shared;

    Plan(const Driver& driver, Spec config) : spec(config), module(driver, spec.image) {
        // Each DeepGEMM image contains exactly one template instantiation.
        unsigned count;
        driver.check(driver.cuModuleGetFunctionCount(&count, module.handle), "count DeepGEMM kernels");
        if (count != 1) throw std::runtime_error("expected one DeepGEMM entry");
        driver.check(driver.cuModuleEnumerateFunctions(&kernel, 1, module.handle), "find DeepGEMM entry");
        const auto scales = spec.k / 128 * (128 % spec.bn == 0 ? 4 : 8);
        shared = 2 * spec.bm * spec.bn + ceil_div(scales, 8) * 8 +
                 spec.stages * ((spec.bm + spec.bn) * 128 + spec.bm * 4 + 16);
        driver.check(
            driver.cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared),
            "DeepGEMM shared memory");
    }

    CUtensorMap descriptor(Address addr, CUtensorMapDataType type, U32 bytes, U32 width, U32 height, U32 cols,
                           U32 rows, CUtensorMapSwizzle swizzle) const {
        CUtensorMap map{};
        const cuuint64_t shape[] = {width, height}, pitch = width * bytes;
        const cuuint32_t box[] = {cols, rows}, strides[] = {1, 1};
        const auto& driver = module.driver;
        driver.check(driver.cuTensorMapEncodeTiled(&map, type, 2, reinterpret_cast<void*>(addr), shape,
                                                   &pitch, box, strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                   swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
                     "TMA descriptor");
        return map;
    }

    void launch(CUstream stream, const QwenModel& model, const QwenProjection& proj, Address output, U32 rows,
                U32 pitch) const {
        const auto wide = CU_TENSOR_MAP_SWIZZLE_128B;
        const auto layout = spec.swizzle == 32   ? CU_TENSOR_MAP_SWIZZLE_32B
                            : spec.swizzle == 64 ? CU_TENSOR_MAP_SWIZZLE_64B
                                                 : wide;
        auto n = spec.n, k = spec.k;
        // CUDA copies the four tensor maps into the graph at capture time.
        auto act = descriptor(model.quantized, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, k, rows, 128, spec.bm, wide);
        auto weight = descriptor(proj.weight, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, k, n, 128, spec.bn, wide);
        auto dst = descriptor(output, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, n, rows, spec.swizzle / 2, spec.bm,
                              layout);
        auto scales = descriptor(model.scales, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, pitch, k / 128, spec.bm, 1,
                                 CU_TENSOR_MAP_SWIZZLE_NONE);
        Address scale_b = proj.scales_fp32, unused = 0;
        void* args[] = {&scale_b, &unused, &unused, &rows, &n, &k, &act, &weight, &dst, &scales};
        const auto& driver = module.driver;
        driver.check(driver.cuLaunchKernel(kernel, spec.grid, 1, 1, 128 + spec.bm * 2, 1, 1, shared, stream,
                                           args, nullptr),
                     "DeepGEMM launch");
    }
};

struct Kernel {
    const char* name;
    CUfunction function;
    Kernel(const Module& module, const char* name) : name(name), function(module.get(name)) {}
};

template <class Function> const char* guarded(Function call) noexcept {
    try {
        call();
        return nullptr;
    } catch (const std::exception& error) {
        static thread_local char message[512];
        std::snprintf(message, sizeof(message), "%s", error.what());
        return message;
    } catch (...) {
        return "unknown CUDA operator error";
    }
}

} // namespace

struct QwenOps {
    Driver driver;
    CUstream stream;
    Module gemm{driver, image_projection}, point{driver, image_pointwise};
    Module gdn{driver, image_recurrent}, attn{driver, image_attention};
    std::vector<std::unique_ptr<Plan>> plans;

#define KERNEL(module, name)                                                                                 \
    Kernel name {                                                                                            \
        module, #name                                                                                        \
    }
    KERNEL(gemm, projection);
    KERNEL(gemm, projection_wide);
    KERNEL(gemm, proj8);
    KERNEL(gemm, proj16);
    KERNEL(gemm, proj32);
    KERNEL(gemm, proj2k);
    KERNEL(gemm, proj4k);
    KERNEL(gemm, proj8k);
    KERNEL(gemm, gates20);
    KERNEL(gemm, gates5);
    KERNEL(gemm, lm_head);
    KERNEL(gemm, lm16);
    KERNEL(gemm, lm32);
    KERNEL(point, embedding);
    KERNEL(point, rms_norm);
    KERNEL(point, quant);
    KERNEL(point, quant8);
    KERNEL(point, quant_tma);
    KERNEL(point, swiglu_quant);
    KERNEL(point, swiglu_quant8);
    KERNEL(point, swiglu_tma);
    KERNEL(point, merge2);
    KERNEL(point, merge4);
    KERNEL(point, merge8);
    KERNEL(point, gate_reduce5);
    KERNEL(point, gate_reduce20);
    KERNEL(point, gather_last);
    KERNEL(point, argmax);
    KERNEL(point, sample);
    KERNEL(gdn, conv);
    KERNEL(gdn, conv_step);
    KERNEL(gdn, prepare_delta);
    KERNEL(gdn, delta);
    KERNEL(gdn, delta_step);
    KERNEL(gdn, delta_matrix);
    KERNEL(gdn, gated_norm);
    KERNEL(gdn, gated_norm8);
    KERNEL(attn, rope_kv);
    KERNEL(attn, rope_step);
    KERNEL(attn, attention);
    KERNEL(attn, decode_single);
    KERNEL(attn, decode_gqa);
#undef KERNEL

    explicit QwenOps(CUstream stream) : stream(stream) {
        for (auto spec : std::initializer_list<Spec>{
#include "plans.inc"
             })
            plans.push_back(std::make_unique<Plan>(driver, spec));
    }

    template <class... Args> void launch(const Kernel& kernel, U32 width, U32 height, Args... args) const {
        static_assert(((sizeof(Args) == 4 || sizeof(Args) == 8) && ...));
        void* params[] = {&args...};
        driver.check(
            driver.cuLaunchKernel(kernel.function, width, height, 1, 1, 1, 1, 0, stream, params, nullptr),
            kernel.name);
    }

    const Plan* select(const QwenProjection& proj, U32 rows) const {
        if (rows <= 32) return nullptr;
        const U32 batch = ceil_div(rows, 64) % 2 == 0 ? 128 : 64;
        // Above 128 rows split K wins on the long MLP down projection and
        // avoids a half-empty 128-row output tile on uneven batch classes.
        if (rows > 128 && proj.output == hidden && (batch == 64 || proj.input == intermediate))
            return nullptr;
        for (auto& plan : plans) {
            const auto& spec = plan->spec;
            if (spec.batch == batch && spec.n == proj.output && spec.k == proj.input) return plan.get();
        }
        return nullptr;
    }

    void linear(const QwenModel& model, const QwenProjection& proj, Address input, Address output, U32 rows,
                bool decode) const {
        const auto* plan = decode ? select(proj, rows) : nullptr;
        const bool glu = proj.input == intermediate;
        const U32 groups = proj.input / 128, pitch = ceil_div(rows, 4) * 4;
        const U32 pack = plan || rows > 16 ? 8 : glu ? 2 : 1;
        const auto& quantizer = glu ? (plan        ? swiglu_tma
                                       : pack == 8 ? swiglu_quant8
                                                   : swiglu_quant)
                                    : (plan        ? quant_tma
                                       : pack == 8 ? quant8
                                                   : quant);
        launch(quantizer, rows * groups / pack, 1, input, model.quantized, model.scales, pitch, groups);
        if (plan) return plan->launch(stream, model, proj, output, rows, pitch);

        struct Shape {
            const Kernel& kernel;
            U32 height, width, parts;
        };
        const auto shape = [&]() -> Shape {
            if (!decode && rows >= 512) return {projection_wide, 128, 64, 1};
            if (!decode) return {projection, 64, 64, 1};
            if (rows <= 8) return {proj8, 8, 128, 2};
            if (rows <= 16) return {proj16, 16, 128, 2};
            if (rows <= 32) return {proj32, 32, 128, 2};
            if (proj.output != hidden) return {proj2k, 64, 64, 2};
            if (rows <= 64) return {proj8k, 64, 64, 8};
            return {proj4k, 64, 64, 4};
        }();
        launch(shape.kernel, proj.output / shape.width, ceil_div(rows, shape.height) * shape.parts,
               model.quantized, proj.weight, model.scales, proj.scales, output, model.partials, rows,
               proj.output, proj.input);
        if (shape.parts > 1) {
            const auto& merge = shape.parts == 2 ? merge2 : shape.parts == 4 ? merge4 : merge8;
            launch(merge, rows * proj.output / 512, 1, model.partials, output, rows * proj.output);
        }
    }

    void forward(const QwenModel& model, U32 rows, U32 batch, bool decode) const {
        if (!batch || batch > model.slots || rows < batch || rows > model.capacity ||
            (decode && rows != batch))
            throw std::invalid_argument("invalid forward shape");
        const auto seq = model.sequences;
        // Each packed sequence has at least one token. Equality means the
        // owner and first-row lookups are identities, including cache tails.
        const bool single = rows == batch;
        launch(embedding, 20, rows, model.tokens, model.embedding, model.residual);
        auto normalize = [&](Address gamma, U32 add) {
            launch(rms_norm, rows, 1, model.hidden, model.residual, gamma, model.normalized, add);
        };
        for (U32 index = 0; index < 64; ++index) {
            const auto& layer = model.layers[index];
            normalize(layer.pre, index != 0);
            linear(model, layer.input, model.normalized, model.packed, rows, decode);
            if (index % 4 != 3) {
                const Address base = (index - index / 4) * model.slots;
                const Address state = model.state + base * 48 * 128 * 128 * sizeof(float);
                const Address history = model.history + base * 10240 * 3 * 2;
                const bool small = rows <= 16;
                launch(small ? gates20 : gates5, small ? 60 : 15, ceil_div(rows, 16), model.normalized,
                       layer.ba, model.partials, rows);
                launch(small ? gate_reduce20 : gate_reduce5, ceil_div(96 * rows, small ? 128 : 512), 1,
                       model.partials, model.gates, rows);
                launch(decode ? conv_step : conv, decode ? 20 : 80, batch, model.packed, layer.conv, history,
                       seq, model.mixed);
                if (single && (!decode || batch < 8)) {
                    launch(delta_step, 192, batch, model.mixed, model.gates, layer.decay, layer.bias, state,
                           seq, model.intermediate);
                } else {
                    // The input projection has finished reading the FP8 workspace.
                    // Reuse it until the output projection quantizes on this stream.
                    static_assert(4224 * sizeof(float) <= intermediate);
                    launch(prepare_delta, 16, rows, model.mixed, model.gates, layer.decay, layer.bias,
                           model.quantized);
                    launch(decode ? delta_matrix : delta, decode ? 192 : 384, batch, model.mixed,
                           model.quantized, state, seq, model.intermediate);
                }
                launch(rows < 32 ? gated_norm : gated_norm8, rows < 32 ? 48 : 6, rows, model.intermediate,
                       model.packed, layer.norm, model.attended);
            } else {
                const Address stride = Address(model.slots) * model.context * 2048;
                const Address key = model.kv + 2 * (index / 4) * stride, value = key + stride;
                launch(single ? rope_step : rope_kv, 28, rows, model.packed, layer.query, layer.key,
                       model.rotary, seq, model.owners, model.intermediate, key, value, model.context);
                if (decode && model.context % 64 == 0 && batch >= 8) {
                    launch(decode_gqa, 4, batch, model.intermediate, model.packed, key, value, seq,
                           model.attended, model.context, model.slots * model.context);
                } else if (single) {
                    launch(decode_single, 24, rows, model.intermediate, model.packed, key, value, seq,
                           model.attended, model.context);
                } else {
                    launch(attention, 24, rows, model.intermediate, model.packed, key, value, seq,
                           model.owners, model.attended, model.context);
                }
            }
            linear(model, layer.output, model.attended, model.hidden, rows, decode);
            normalize(layer.post, 1);
            linear(model, layer.up, model.normalized, model.packed, rows, decode);
            linear(model, layer.down, model.packed, model.hidden, rows, decode);
        }
        normalize(model.norm, 1);
        if (!decode) launch(gather_last, 20, batch, model.normalized, seq, model.last);
        const Address last = decode ? model.normalized : model.last;
        const U32 tail = batch % 64 <= 32 ? batch % 64 : 0, prefix = batch - tail;
        if (prefix)
            launch(lm_head, vocab / 128, ceil_div(prefix, 64), last, model.head, model.logits, prefix);
        if (tail)
            launch(tail <= 16 ? lm16 : lm32, vocab / 64, 1, last + prefix * hidden * 2, model.head,
                   model.logits + prefix * vocab * 2, tail);
        launch(argmax, 32, batch, model.logits, model.maxima, model.indices);
        launch(sample, batch, 1, model.maxima, model.indices, model.tokens, seq);
    }
};

extern "C" const char* qwen_create(QwenOps** out, void* stream) {
    return guarded([&] { *out = new QwenOps(static_cast<CUstream>(stream)); });
}

extern "C" const char* qwen_forward(QwenOps* ops, const QwenModel* model, U32 rows, U32 batch, U32 decode) {
    return guarded([&] { ops->forward(*model, rows, batch, decode != 0); });
}

extern "C" void qwen_destroy(QwenOps* ops) {
    delete ops;
}
