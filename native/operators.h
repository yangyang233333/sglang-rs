#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// All addresses are borrowed CUdeviceptr values. The scheduler keeps their
// allocations alive through graph destruction and owns the only CUDA stream.
typedef struct QwenOps QwenOps;
typedef struct {
    uint64_t weight, scales, scales_fp32;
    uint32_t input, output;
} QwenProjection;

typedef struct {
    QwenProjection input, output, up, down;
    uint64_t pre, post;
    uint64_t ba, conv, decay, bias, norm;
    uint64_t query, key;
} QwenLayer;

typedef struct {
    uint64_t embedding, norm, head, rotary, state, history, kv;
    uint64_t tokens, sequences, owners, residual, hidden, normalized, packed;
    uint64_t attended, intermediate, mixed, gates, partials, quantized, scales;
    uint64_t last, logits, maxima, indices;
    uint32_t slots, context, capacity;
    QwenLayer layers[64];
} QwenModel;

// Null means success. Error messages are valid until the next call on the
// same thread. No C++ exceptions cross this boundary.
const char* qwen_create(QwenOps** out, void* stream);
const char* qwen_forward(QwenOps* ops, const QwenModel* model, uint32_t rows, uint32_t batch,
                         uint32_t decode);
void qwen_destroy(QwenOps* ops);

#ifdef __cplusplus
}
#endif
