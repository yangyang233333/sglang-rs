#include "tiles.cuh"

// Only the input workspace has padded rows. Mask stores at the true end of
// each split so a partial tile cannot overwrite the next split's first row.
template <int Height, int Width, class Element>
__tile__ void store_rows(Element* out, int top, int left, int rows, int stride,
                         Tile<Element, Height, Width> values) {
    auto lanes = offsets<Height * Width>();
    auto row = lanes / Width + top;
    auto dest = row * ct::assume_divisible<32>(Tile<int>{stride}) + lanes % Width + left;
    ct::store_masked(aligned(out) + dest, reshape<Height * Width>(values), row < rows);
}

// One K iteration consumes exactly one FP8 scale group. Small batches put
// the weights on the left to avoid a mostly empty 64-row activation MMA.
template <int Height, int Width, int Parts>
__tile__ void project(fp8* __restrict__ input, fp8* __restrict__ weight, float* __restrict__ scales,
                      bf16* __restrict__ weight_scales, bf16* __restrict__ out, float* __restrict__ partial,
                      int rows, int columns, int inner) {
    const int block = ct::bid().y / Parts, split = ct::bid().y % Parts;
    const int col = ct::bid().x, top = block * Height, left = col * Width;
    const int padded = (rows + Height - 1) / Height * Height;
    const int stride = static_cast<int>(ct::assume_divisible<128>(Tile<int>{inner}));
    const int groups = inner / 128;
    auto act = ct::partition_view{ct::tensor_span{aligned(input), ct::extents{padded, stride}},
                                  ct::shape<Height, 128>{}};
    auto weights = ct::partition_view{ct::tensor_span{aligned(weight), ct::extents{columns, stride}},
                                      ct::shape<Width, 128>{}};
    auto scale_base = ct::min(offsets<Height>(top), rows - 1) * groups;
    auto accum = floats<Height, Width>();
    for (auto group : ct::irange(split * groups / Parts, (split + 1) * groups / Parts)) {
        Tile<fp8, Height, 128> data;
        Tile<fp8, Width, 128> filters;
        [[cutile::hint(0, latency = 4, allow_tma = true)]] data = act.load(block, group);
        [[cutile::hint(0, latency = 4, allow_tma = true)]] filters = weights.load(col, group);
        Tile<float, Height, Width> dot;
        if constexpr (Height < 64) {
            dot = ct::transpose(ct::mma(filters, ct::transpose(data), floats<Width, Height>()));
        } else {
            dot = ct::mma(data, ct::transpose(filters), floats<Height, Width>());
        }
        auto activation_scale = ct::load(scales + (scale_base + group));
        auto weight_scale = read_bf<1>(weight_scales, left / 128 * groups + group);
        accum = ct::fma(dot, reshape<Height, 1>(activation_scale * weight_scale), accum);
    }
    if constexpr (Parts == 1) {
        store_rows<Height, Width>(out, top, left, rows, columns, ct::element_cast<bf16>(accum));
    } else {
        store_rows<Height, Width>(partial, split * rows + top, left, (split + 1) * rows, columns, accum);
    }
}

#define PROJECT(name, height, width, parts, ...)                                                             \
    extern "C" __VA_ARGS__ __tile_global__ void name(                                                        \
        fp8* __restrict__ input, fp8* __restrict__ weight, float* __restrict__ scales,                       \
        bf16* __restrict__ weight_scales, bf16* __restrict__ out, float* __restrict__ partial, int rows,     \
        int columns, int inner) {                                                                            \
        project<height, width, parts>(input, weight, scales, weight_scales, out, partial, rows, columns,     \
                                      inner);                                                                \
    }

PROJECT(projection, 64, 64, 1, [[cutile::hint(0, occupancy = 2)]])
PROJECT(projection_wide, 128, 64, 1, [[cutile::hint(0, occupancy = 3)]])
PROJECT(proj8, 8, 128, 2, [[cutile::hint(0, occupancy = 2)]])
PROJECT(proj16, 16, 128, 2, [[cutile::hint(0, occupancy = 2)]])
PROJECT(proj32, 32, 128, 2, [[cutile::hint(0, occupancy = 2)]])
PROJECT(proj2k, 64, 64, 2, [[cutile::hint(0, occupancy = 3)]])
PROJECT(proj4k, 64, 64, 4, [[cutile::hint(0, occupancy = 3)]])
PROJECT(proj8k, 64, 64, 8, [[cutile::hint(0, occupancy = 3)]])

// For a small tail, transpose the product instead of computing a full 64
// rows of logits for every vocabulary tile. K still accumulates in FP32.
template <int Height, int Width, int Depth>
__tile__ void logits(bf16* __restrict__ input, bf16* __restrict__ weight, bf16* __restrict__ out, int rows) {
    const int block = ct::bid().y, col = ct::bid().x;
    const int padded = (rows + Height - 1) / Height * Height;
    auto act = ct::partition_view{ct::tensor_span{aligned(input), ct::extents{padded, 5120_ic}},
                                  ct::shape<Height, Depth>{}};
    auto weights = ct::partition_view{ct::tensor_span{aligned(weight), ct::extents{248320_ic, 5120_ic}},
                                      ct::shape<Width, Depth>{}};
    constexpr bool Flip = Height < 64;
    auto accum = floats < Flip ? Width : Height, Flip ? Height : Width > ();
    for (auto group : ct::irange(0, 5120 / Depth)) {
        Tile<bf16, Height, Depth> data;
        Tile<bf16, Width, Depth> filters;
        [[cutile::hint(0, latency = 4, allow_tma = true)]] data = act.load(block, group);
        [[cutile::hint(0, latency = 4, allow_tma = true)]] filters = weights.load(col, group);
        if constexpr (Flip)
            accum = ct::mma(filters, ct::transpose(data), accum);
        else
            accum = ct::mma(data, ct::transpose(filters), accum);
    }
    Tile<float, Height, Width> result;
    if constexpr (Flip)
        result = ct::transpose(accum);
    else
        result = accum;
    store_rows<Height, Width>(out, block * Height, col * Width, rows, 248320, ct::element_cast<bf16>(result));
}

extern "C" __tile_global__ void lm_head(bf16* __restrict__ input, bf16* __restrict__ weight,
                                        bf16* __restrict__ out, int rows) {
    logits<64, 128, 64>(input, weight, out, rows);
}

extern "C" [[cutile::hint(0, occupancy = 2)]] __tile_global__ void
lm16(bf16* __restrict__ input, bf16* __restrict__ weight, bf16* __restrict__ out, int rows) {
    logits<16, 64, 128>(input, weight, out, rows);
}

extern "C" [[cutile::hint(0, occupancy = 3)]] __tile_global__ void
lm32(bf16* __restrict__ input, bf16* __restrict__ weight, bf16* __restrict__ out, int rows) {
    logits<32, 64, 64>(input, weight, out, rows);
}

template <int Depth, int Steps>
__tile__ void gates(bf16* __restrict__ input, bf16* __restrict__ weight, float* __restrict__ partial,
                    int rows) {
    const int split = ct::bid().x / 3, col = ct::bid().x % 3, block = ct::bid().y;
    const int padded = (rows + 15) / 16 * 16;
    auto act = ct::partition_view{ct::tensor_span{aligned(input), ct::extents{padded, 5120_ic}},
                                  ct::shape<16, Depth>{}};
    auto weights = ct::partition_view{ct::tensor_span{aligned(weight), ct::extents{96_ic, 5120_ic}},
                                      ct::shape<32, Depth>{}};
    auto accum = floats<16, 32>();
    for (auto step : ct::irange(0, Steps)) {
        const int group = split * Steps + step;
        accum = ct::mma(act.load(block, group), ct::transpose(weights.load(col, group)), accum);
    }
    store_rows<16, 32>(partial, split * rows + block * 16, col * 32, (split + 1) * rows, 96, accum);
}

extern "C" __tile_global__ void gates20(bf16* __restrict__ input, bf16* __restrict__ weight,
                                        float* __restrict__ partial, int rows) {
    gates<256, 1>(input, weight, partial, rows);
}

extern "C" __tile_global__ void gates5(bf16* __restrict__ input, bf16* __restrict__ weight,
                                       float* __restrict__ partial, int rows) {
    gates<128, 8>(input, weight, partial, rows);
}
