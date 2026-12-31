#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;
using bf16 = __nv_bfloat16;
using fp8 = __nv_fp8_e4m3;
template <class Element, size_t... Dims> using Tile = ct::tile<Element, ct::shape<Dims...>>;

template <int Width> __tile__ auto offsets(int start = 0) {
    return ct::iota<Tile<int, Width>>() + start;
}

template <class Element> __tile__ Element* aligned(Element* ptr) {
    return static_cast<Element*>(ct::assume_aligned<16>(Tile<Element*>{ptr}));
}

template <int Width> __tile__ auto read_bf(bf16* ptr, int start) {
    return ct::element_cast<float>(ct::load(ptr + offsets<Width>(start)));
}

// Only for dense stripes with 16-byte aligned origins. Keep scalar gate
// reads and order-sensitive reductions on the unhinted path.
template <int Width> __tile__ auto read_aligned(bf16* ptr, int start) {
    return ct::element_cast<float>(ct::load(aligned(ptr + start) + offsets<Width>()));
}

template <size_t... Dims> __tile__ auto floats(float value = 0.0f) {
    return ct::full<Tile<float, Dims...>>(value);
}

template <size_t... Dims, class Value> __tile__ auto reshape(Value value) {
    return ct::reshape<ct::shape<Dims...>>(value);
}

// Match the original activation/softmax division mode. Quantization uses
// explicit round-to-nearest instead, including the group scale calculation.
template <class Numerator, class Denominator> __tile__ auto divide(Numerator num, Denominator den) {
    return ct::div(num, den, ct::round_approximate_t{}, ct::round_subnormals_to_zero_t{});
}

template <class Value> __tile__ auto sigmoid(Value value) {
    return divide(1.0f, 1.0f + ct::exp(-value));
}
