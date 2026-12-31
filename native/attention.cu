#include "tiles.cuh"

// Each sequence record is (slot, packed start, length, previous KV length).
// The last four blocks rotate and append K/V once per shared head.
template <bool Decode>
__tile__ void
normalize_rope(bf16* __restrict__ packed, bf16* __restrict__ q_weight, bf16* __restrict__ k_weight,
               bf16* __restrict__ rotary, int* __restrict__ sequences, int* __restrict__ owners,
               bf16* __restrict__ queries, bf16* __restrict__ keys, bf16* __restrict__ values, int context) {
    const int head = ct::bid().x, row = ct::bid().y;
    const int seq = (Decode ? row : owners[row]) * 4;
    const int position = sequences[seq + 3] + (Decode ? 0 : row - sequences[seq + 1]);
    const int start = row * 14336 + (head < 24 ? head * 512 : 12288 + (head - 24) * 256);
    auto raw = read_bf<256>(packed, start);
    auto gamma = head < 24 ? read_bf<256>(q_weight, 0) : read_bf<256>(k_weight, 0);
    auto factor = ct::rsqrt(ct::sum<0>(raw * raw) * (1.0f / 256) + 1.e-6f);
    auto norm = ct::element_cast<bf16>(raw * factor * (1.0f + gamma));
    auto data = ct::element_cast<float>(norm);
    auto lanes = offsets<256>();
    auto first = lanes < 32;
    auto paired = ct::select(first, lanes + 32, lanes - 32);
    auto other = ct::element_cast<float>(ct::load(packed + (start + paired)));
    auto partner_gamma =
        ct::element_cast<float>(head < 24 ? ct::load(q_weight + paired) : ct::load(k_weight + paired));
    auto rounded = ct::element_cast<bf16>(other * factor * (1.0f + partner_gamma));
    auto partner = ct::element_cast<float>(rounded);
    auto angle = lanes % 32 + position * 64;
    auto cosine = ct::element_cast<float>(ct::load(rotary + angle));
    auto sine = ct::element_cast<float>(ct::load(rotary + (angle + 32)));
    auto turned = data * cosine + ct::select(first, -partner, partner) * sine;
    auto result = ct::element_cast<bf16>(ct::select(lanes < 64, turned, data));
    if (head < 24) {
        ct::store(queries + offsets<256>(row * 6144 + head * 256), result);
    } else {
        auto ids = offsets<256>((sequences[seq] * context + position) * 1024 + (head - 24) * 256);
        ct::store(keys + ids, result);
        ct::store(values + ids, ct::load(packed + offsets<256>(start + 1024)));
    }
}

extern "C" __tile_global__ void rope_kv(bf16* __restrict__ packed, bf16* __restrict__ q_weight,
                                        bf16* __restrict__ k_weight, bf16* __restrict__ rotary,
                                        int* __restrict__ sequences, int* __restrict__ owners,
                                        bf16* __restrict__ queries, bf16* __restrict__ keys,
                                        bf16* __restrict__ values, int context) {
    normalize_rope<false>(packed, q_weight, k_weight, rotary, sequences, owners, queries, keys, values,
                          context);
}

extern "C" __tile_global__ void rope_step(bf16* __restrict__ packed, bf16* __restrict__ q_weight,
                                          bf16* __restrict__ k_weight, bf16* __restrict__ rotary,
                                          int* __restrict__ sequences, int* __restrict__ owners,
                                          bf16* __restrict__ queries, bf16* __restrict__ keys,
                                          bf16* __restrict__ values, int context) {
    normalize_rope<true>(packed, q_weight, k_weight, rotary, sequences, owners, queries, keys, values,
                         context);
}

// Packed prompts and unaligned slot strides use a causal per-query scan.
template <bool Decode>
__tile__ void causal(bf16* __restrict__ queries, bf16* __restrict__ packed, bf16* __restrict__ keys,
                     bf16* __restrict__ values, int* __restrict__ sequences, int* __restrict__ owners,
                     bf16* __restrict__ out, int context) {
    const int head = ct::bid().x, row = ct::bid().y;
    const int seq = (Decode ? row : owners[row]) * 4;
    const int length = sequences[seq + 3] + (Decode ? 0 : row - sequences[seq + 1]) + 1;
    const int offset = row * 6144 + head * 256;
    auto query = reshape<1, 256>(read_bf<256>(queries, offset));
    auto lanes = offsets<4096>();
    auto base = lanes % 256 + sequences[seq] * context * 1024 + head / 6 * 256;
    auto peak = floats<1>(-1.e35f), mass = floats<1>();
    auto accum = floats<256>();
    for (auto part : ct::irange(0, (length + 15) / 16)) {
        const int start = part * 16;
        auto pos = lanes / 256 + start;
        auto ids = base + pos * 1024;
        auto pad = ct::element_cast<bf16>(floats<1>());
        Tile<bf16, 4096> raw_key, raw_value;
        if constexpr (Decode) {
            raw_key = ct::load_masked(keys + ids, pos < length, pad);
            raw_value = ct::load_masked(values + ids, pos < length, pad);
        } else {
            [[cutile::hint(0, latency = 4)]] raw_key = ct::load_masked(keys + ids, pos < length, pad);
            [[cutile::hint(0, latency = 4)]] raw_value = ct::load_masked(values + ids, pos < length, pad);
        }
        auto key = ct::element_cast<float>(reshape<16, 256>(raw_key));
        auto value = ct::element_cast<float>(reshape<16, 256>(raw_value));
        auto dots = reshape<16>(ct::sum<1>(key * query));
        auto scores = ct::select(offsets<16>(start) < length, dots * 0.0625f, floats<16>(-1.e35f));
        auto next = ct::max(peak, ct::reduce_max<0>(scores));
        auto alpha = ct::exp(peak - next);
        auto probs = ct::exp(scores - next);
        accum = accum * alpha + reshape<256>(ct::sum<0>(value * reshape<16, 1>(probs)));
        mass = mass * alpha + ct::sum<0>(probs);
        peak = next;
    }
    auto gate = read_bf<256>(packed, row * 14336 + head * 512 + 256);
    ct::store(out + offsets<256>(offset), ct::element_cast<bf16>(divide(accum, mass) * sigmoid(gate)));
}

extern "C" __tile_global__ void attention(bf16* __restrict__ queries, bf16* __restrict__ packed,
                                          bf16* __restrict__ keys, bf16* __restrict__ values,
                                          int* __restrict__ sequences, int* __restrict__ owners,
                                          bf16* __restrict__ out, int context) {
    causal<false>(queries, packed, keys, values, sequences, owners, out, context);
}

extern "C" __tile_global__ void decode_single(bf16* __restrict__ queries, bf16* __restrict__ packed,
                                              bf16* __restrict__ keys, bf16* __restrict__ values,
                                              int* __restrict__ sequences, bf16* __restrict__ out,
                                              int context) {
    causal<true>(queries, packed, keys, values, sequences, nullptr, out, context);
}

// One CTA reuses K/V across six queries. The MMA needs 16 rows; the extra
// rows neither address another slot nor participate in the output store.
extern "C" [[cutile::hint(0, occupancy = 2)]] __tile_global__ void decode_gqa(bf16* queries, bf16* packed,
                                                                              bf16* keys, bf16* values,
                                                                              int* sequences, bf16* out,
                                                                              int context, int capacity) {
    const int head = ct::bid().x, row = ct::bid().y;
    const int slot = sequences[row * 4], length = sequences[row * 4 + 3] + 1;
    auto lanes = offsets<4096>();
    auto valid = lanes < 1536;
    auto ids = lanes + row * 6144 + head * 1536;
    auto pad = ct::element_cast<bf16>(floats<1>());
    auto query = reshape<16, 256>(ct::load_masked(aligned(queries) + ids, valid, pad));
    auto key_view = ct::partition_view{ct::tensor_span{aligned(keys), ct::extents{capacity, 1024_ic}},
                                       ct::shape<64, 256>{}};
    auto value_view = ct::partition_view{ct::tensor_span{aligned(values), ct::extents{capacity, 1024_ic}},
                                         ct::shape<64, 256>{}};
    auto peak = floats<16, 1>(-1.e35f), mass = floats<16, 1>();
    auto accum = floats<16, 256>();
    for (auto part : ct::irange(0, (length + 63) / 64)) {
        const int block = slot * (context / 64) + part;
        Tile<bf16, 64, 256> key, raw;
        [[cutile::hint(0, latency = 1, allow_tma = true)]] key = key_view.load(block, head);
        [[cutile::hint(0, latency = 1, allow_tma = true)]] raw = value_view.load(block, head);
        auto dots = ct::mma(query, ct::transpose(key), floats<16, 64>());
        auto live = offsets<64>(part * 64) < length;
        // Zero probability alone cannot suppress an uninitialized NaN in V.
        auto value = ct::select(reshape<64, 1>(live), raw, ct::element_cast<bf16>(floats<64, 256>()));
        auto scores = ct::select(reshape<1, 64>(live), dots * 0.0625f, floats<16, 64>(-1.e35f));
        auto next = ct::max(peak, ct::reduce_max<1>(scores));
        auto alpha = ct::exp(peak - next);
        auto probs = ct::exp(scores - next);
        accum = ct::mma(ct::element_cast<bf16>(probs), value, accum * alpha);
        mass = mass * alpha + ct::sum<1>(probs);
        peak = next;
    }
    auto gate_ids = lanes + (lanes / 256) * 256 + row * 14336 + head * 3072 + 256;
    auto gate = ct::element_cast<float>(ct::load_masked(aligned(packed) + gate_ids, valid, pad));
    auto result = ct::element_cast<bf16>(reshape<4096>(divide(accum, mass)) * sigmoid(gate));
    ct::store_masked(aligned(out) + ids, result, valid);
}
