#include "tiles.cuh"

extern "C" __tile_global__ void embedding(int* __restrict__ tokens, bf16* __restrict__ weights,
                                          bf16* __restrict__ output) {
    const int row = ct::bid().y;
    auto cols = offsets<256>(ct::bid().x * 256);
    ct::store(aligned(output) + (row * 5120 + cols),
              ct::load(aligned(weights) + (tokens[row] * 5120 + cols)));
}

extern "C" __tile_global__ void gather_last(bf16* __restrict__ hidden, int* __restrict__ sequences,
                                            bf16* __restrict__ output) {
    const int row = ct::bid().y;
    const int last = sequences[row * 4 + 1] + sequences[row * 4 + 2] - 1;
    auto cols = offsets<256>(ct::bid().x * 256);
    ct::store(aligned(output) + (row * 5120 + cols), ct::load(aligned(hidden) + (last * 5120 + cols)));
}

// Normalize the full-precision residual sum; only round the saved skip path.
extern "C" __tile_global__ void rms_norm(bf16* __restrict__ input, bf16* __restrict__ residual,
                                         bf16* __restrict__ weight, bf16* __restrict__ out, int add) {
    const int row = ct::bid().x;
    auto squares = floats<1024>();
    for (auto chunk : ct::irange(0, 5)) {
        const int start = row * 5120 + chunk * 1024;
        auto values = read_bf<1024>(residual, start);
        if (add) values = values + read_bf<1024>(input, start);
        squares = squares + values * values;
    }
    auto scale = ct::rsqrt(ct::sum<0>(squares) * (1.0f / 5120) + 1.e-6f);
    for (auto chunk : ct::irange(0, 5)) {
        const int start = row * 5120 + chunk * 1024;
        auto values = read_aligned<1024>(residual, start);
        if (add) {
            values = values + read_aligned<1024>(input, start);
            ct::store(aligned(residual) + offsets<1024>(start), ct::element_cast<bf16>(values));
        }
        auto gamma = read_aligned<1024>(weight, chunk * 1024);
        ct::store(aligned(out) + offsets<1024>(start),
                  ct::element_cast<bf16>(values * scale * (1.0f + gamma)));
    }
}

template <int Height, bool Transpose, bool SwiGlu>
__tile__ void group_quant(bf16* __restrict__ input, fp8* __restrict__ codes, float* __restrict__ scales,
                          int pitch, int groups) {
    constexpr int Count = Height * 128;
    const int group = ct::bid().x * Height, start = group * 128;
    Tile<bf16, Count> raw;
    if constexpr (SwiGlu) {
        // Adjacent gate/up projections share one row. Preserve the checkpoint's
        // BF16 activation rounding before calculating each group's FP8 scale.
        const int base = start + start / 17408 * 17408;
        auto gate = read_aligned<Count>(input, base);
        auto up = read_aligned<Count>(input, base + 17408);
        raw = ct::element_cast<bf16>(divide(gate, 1.0f + ct::exp(-gate)) * up);
    } else {
        raw = ct::load(aligned(input) + offsets<Count>(start));
    }
    auto values = ct::element_cast<float>(reshape<Height, 128>(raw));
    auto peaks = reshape<Height>(ct::reduce_max<1>(ct::abs(values)));
    auto scale = ct::div(ct::max(peaks, 1.e-10f), 448.0f, ct::round_ties_to_even_t{});
    auto scaled = ct::div(values, reshape<Height, 1>(scale), ct::round_ties_to_even_t{});
    ct::store(aligned(codes) + offsets<Count>(start), ct::element_cast<fp8>(reshape<Count>(scaled)));
    if constexpr (Transpose) {
        // The TMA layout aligns only the scale stride, never the batch itself.
        ct::store(scales + (offsets<Height>(group % groups) * pitch + group / groups), scale);
    } else {
        ct::store(scales + offsets<Height>(group), scale);
    }
}

#define QUANT(name, height, tma, glu)                                                                        \
    extern "C" __tile_global__ void name(bf16* __restrict__ input, fp8* __restrict__ codes,                  \
                                         float* __restrict__ scales, int pitch, int groups) {                \
        group_quant<height, tma, glu>(input, codes, scales, pitch, groups);                                  \
    }

QUANT(quant, 1, false, false)
QUANT(quant8, 8, false, false)
QUANT(quant_tma, 8, true, false)
QUANT(swiglu_quant, 2, false, true)
QUANT(swiglu_quant8, 8, false, true)
QUANT(swiglu_tma, 8, true, true)

template <int Width, int Parts>
__tile__ void merge(float* __restrict__ partial, bf16* __restrict__ output, int total) {
    auto ids = offsets<Width>(ct::bid().x * Width);
    auto accum = floats<Width>();
    for (auto part : ct::irange(0, Parts)) {
        accum = accum + ct::load(aligned(partial + part * total) + ids);
    }
    ct::store(aligned(output) + ids, ct::element_cast<bf16>(accum));
}

#define MERGE(name, parts)                                                                                   \
    extern "C" __tile_global__ void name(float* __restrict__ partial, bf16* __restrict__ output, int size) { \
        merge<512, parts>(partial, output, size);                                                            \
    }

MERGE(merge2, 2)
MERGE(merge4, 4)
MERGE(merge8, 8)

// The gate matrix is only 96 columns wide. Reduce adjacent rows together,
// masking the last tile so that each split reads exactly its own elements.
template <int Width, int Parts>
__tile__ void gate_reduce(float* __restrict__ partial, bf16* __restrict__ out, int rows) {
    const int total = rows * 96;
    auto ids = offsets<Width>(ct::bid().x * Width);
    auto accum = floats<Width>();
    for (auto part : ct::irange(0, Parts)) {
        accum = accum + ct::load_masked(aligned(partial) + (ids + part * total), ids < total, 0.0f);
    }
    ct::store_masked(aligned(out) + ids, ct::element_cast<bf16>(accum), ids < total);
}

extern "C" __tile_global__ void gate_reduce5(float* __restrict__ partial, bf16* __restrict__ out, int rows) {
    gate_reduce<512, 5>(partial, out, rows);
}

extern "C" __tile_global__ void gate_reduce20(float* __restrict__ partial, bf16* __restrict__ out, int rows) {
    gate_reduce<128, 20>(partial, out, rows);
}

// Reduce 248320 logits in 32 stripes. Padding is negative infinity and ties
// always select the lowest vocabulary ID, even across stripe boundaries.
extern "C" __tile_global__ void argmax(bf16* __restrict__ logits, float* __restrict__ maxima,
                                       int* __restrict__ indices) {
    const int col = ct::bid().x, row = ct::bid().y;
    auto ids = offsets<8192>(col * 8192);
    auto pad = ct::element_bitcast<bf16>(ct::full<Tile<uint16_t, 1>>(0xff80));
    auto raw = ct::load_masked(aligned(logits) + (row * 248320 + ids), ids < 248320, pad);
    auto values = ct::element_cast<float>(raw);
    auto peak = ct::reduce_max<0>(values);
    auto keys = ct::select(values == peak, ids, ct::full<Tile<int, 8192>>(262144));
    maxima[row * 32 + col] = static_cast<float>(peak);
    indices[row * 32 + col] = static_cast<int>(ct::reduce_min<0>(keys));
}

extern "C" __tile_global__ void sample(float* __restrict__ maxima, int* __restrict__ indices,
                                       int* __restrict__ tokens, int* __restrict__ sequences) {
    const int row = ct::bid().x;
    auto ids = offsets<32>(row * 32);
    auto values = ct::load(maxima + ids);
    auto winners = ct::load(indices + ids);
    auto keys = ct::select(values == ct::reduce_max<0>(values), winners, ct::full<Tile<int, 32>>(262144));
    tokens[row] = static_cast<int>(ct::reduce_min<0>(keys));
    sequences[row * 4 + 3] += 1;
}
