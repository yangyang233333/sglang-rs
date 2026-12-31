#include "tiles.cuh"

template <int Width>
__tile__ void filter_row(bf16* out, int row, int col, Tile<float, Width> tap0, Tile<float, Width> tap1,
                         Tile<float, Width> tap2, Tile<float, Width> tap3, Tile<bf16, Width> older,
                         Tile<bf16, Width> previous, Tile<bf16, Width> recent, Tile<bf16, Width> current) {
    auto result = ct::element_cast<float>(older) * tap0 + ct::element_cast<float>(previous) * tap1 +
                  ct::element_cast<float>(recent) * tap2 + ct::element_cast<float>(current) * tap3;
    ct::store(aligned(out) + offsets<Width>(row * 10240 + col),
              ct::element_cast<bf16>(result * sigmoid(result)));
}

// One block owns a disjoint stripe of all three history planes. The decode
// specialization handles one token, while prefill advances a whole chunk.
template <int Width, bool Single>
__tile__ void convolution(bf16* __restrict__ packed, bf16* __restrict__ weights, bf16* __restrict__ history,
                          int* __restrict__ sequences, bf16* __restrict__ out) {
    const int seq = ct::bid().y * 4, col = ct::bid().x * Width;
    const int base = sequences[seq] * 30720 + col;
    const int first = Single ? int(ct::bid().y) : sequences[seq + 1];
    const int count = Single ? 1 : sequences[seq + 2];
    auto older = ct::load(aligned(history) + offsets<Width>(base));
    auto previous = ct::load(aligned(history) + offsets<Width>(base + 10240));
    auto recent = ct::load(aligned(history) + offsets<Width>(base + 20480));
    auto tap0 = read_aligned<Width>(weights, col), tap1 = read_aligned<Width>(weights, col + 10240);
    auto tap2 = read_aligned<Width>(weights, col + 20480), tap3 = read_aligned<Width>(weights, col + 30720);
    // Load eight independent rows before the four-tap MACs. The explicit
    // carry is always the last three real inputs, even for a short chunk.
    const int stop = Single ? 0 : count / 8 * 8;
    if constexpr (!Single) {
        for (auto step : ct::irange(0, stop, 8)) {
            const int row = first + step;
            auto sample0 = ct::load(aligned(packed) + offsets<Width>((row + 0) * 16384 + col));
            auto sample1 = ct::load(aligned(packed) + offsets<Width>((row + 1) * 16384 + col));
            auto sample2 = ct::load(aligned(packed) + offsets<Width>((row + 2) * 16384 + col));
            auto sample3 = ct::load(aligned(packed) + offsets<Width>((row + 3) * 16384 + col));
            auto sample4 = ct::load(aligned(packed) + offsets<Width>((row + 4) * 16384 + col));
            auto sample5 = ct::load(aligned(packed) + offsets<Width>((row + 5) * 16384 + col));
            auto sample6 = ct::load(aligned(packed) + offsets<Width>((row + 6) * 16384 + col));
            auto sample7 = ct::load(aligned(packed) + offsets<Width>((row + 7) * 16384 + col));
            filter_row<Width>(out, row + 0, col, tap0, tap1, tap2, tap3, older, previous, recent, sample0);
            filter_row<Width>(out, row + 1, col, tap0, tap1, tap2, tap3, previous, recent, sample0, sample1);
            filter_row<Width>(out, row + 2, col, tap0, tap1, tap2, tap3, recent, sample0, sample1, sample2);
            filter_row<Width>(out, row + 3, col, tap0, tap1, tap2, tap3, sample0, sample1, sample2, sample3);
            filter_row<Width>(out, row + 4, col, tap0, tap1, tap2, tap3, sample1, sample2, sample3, sample4);
            filter_row<Width>(out, row + 5, col, tap0, tap1, tap2, tap3, sample2, sample3, sample4, sample5);
            filter_row<Width>(out, row + 6, col, tap0, tap1, tap2, tap3, sample3, sample4, sample5, sample6);
            filter_row<Width>(out, row + 7, col, tap0, tap1, tap2, tap3, sample4, sample5, sample6, sample7);
            older = sample5;
            previous = sample6;
            recent = sample7;
        }
    }
    // A load pipeline on this loop can advance the carry out of a one-token
    // chunk twice. The tail uses ordinary loads and never reads past count.
    for (auto step : ct::irange(stop, count)) {
        const int row = first + step;
        auto current = ct::load(aligned(packed) + offsets<Width>(row * 16384 + col));
        filter_row<Width>(out, row, col, tap0, tap1, tap2, tap3, older, previous, recent, current);
        older = previous;
        previous = recent;
        recent = current;
    }
    ct::store(aligned(history) + offsets<Width>(base), older);
    ct::store(aligned(history) + offsets<Width>(base + 10240), previous);
    ct::store(aligned(history) + offsets<Width>(base + 20480), recent);
}

extern "C" __tile_global__ void conv(bf16* __restrict__ packed, bf16* __restrict__ weights,
                                     bf16* __restrict__ history, int* __restrict__ seq,
                                     bf16* __restrict__ out) {
    convolution<128, false>(packed, weights, history, seq, out);
}

extern "C" __tile_global__ void conv_step(bf16* __restrict__ packed, bf16* __restrict__ weights,
                                          bf16* __restrict__ history, int* __restrict__ seq,
                                          bf16* __restrict__ out) {
    convolution<512, true>(packed, weights, history, seq, out);
}

__tile__ auto normalize(Tile<float, 128> values, float factor = 1.0f) {
    return values * ct::rsqrt(ct::sum<0>(values * values) * factor + 1.e-6f);
}

template <size_t Width> __tile__ auto forget_gate(Tile<float, Width> rate, Tile<float, Width> step) {
    auto softplus = ct::select(step > 20.0f, step, ct::log(1.0f + ct::exp(step)));
    return ct::exp(rate * softplus);
}

template <size_t Width> __tile__ auto update_gate(Tile<float, Width> beta) {
    return ct::element_cast<float>(ct::element_cast<bf16>(sigmoid(beta)));
}

// State is FP32 [slot, 48, V, K]. Each 128-wide Q/K pair serves three V heads.
template <int Stripe, bool Fused>
__tile__ auto advance(Tile<float, Stripe, 128> matrix, Tile<float, 128> key, Tile<float, Stripe> value,
                      Tile<float, 1> forget, Tile<float, 1> update) {
    auto faded = matrix * forget;
    auto predicted = reshape<Stripe>(ct::sum<1>(faded * key));
    auto change = reshape<Stripe, 1>((value - predicted) * update);
    if constexpr (Fused)
        return ct::fma(change, key, faded);
    else
        return faded + change * key;
}

// Small decode batches compute Q/K and the two gates inside the state CTA.
extern "C" __tile_global__ void delta_step(bf16* __restrict__ mixed, bf16* __restrict__ gates,
                                           bf16* __restrict__ decay, bf16* __restrict__ bias,
                                           float* __restrict__ state, int* __restrict__ sequences,
                                           bf16* __restrict__ out) {
    const int row = ct::bid().y, lane = ct::bid().x * 32, head = lane / 128;
    auto addr = offsets<4096>((sequences[row * 4] * 6144 + lane) * 128);
    auto matrix = reshape<32, 128>(ct::load(aligned(state) + addr));
    const int src = row * 10240 + head / 3 * 128;
    auto query = normalize(read_bf<128>(mixed, src)) * 0.08838834764831845f;
    auto key = normalize(read_bf<128>(mixed, src + 2048));
    auto value = read_bf<32>(mixed, row * 10240 + 4096 + lane);
    auto rate = -ct::exp(read_bf<1>(decay, head));
    auto step = read_bf<1>(gates, row * 96 + head + 48) + read_bf<1>(bias, head);
    auto update = update_gate(read_bf<1>(gates, row * 96 + head));
    auto next = advance<32, false>(matrix, key, value, forget_gate(rate, step), update);
    auto result = reshape<32>(ct::sum<1>(next * query));
    ct::store(out + offsets<32>(row * 6144 + lane), ct::element_cast<bf16>(result));
    ct::store(aligned(state) + addr, reshape<4096>(next));
}

// Keep the state stripe live across a whole prompt chunk. Q/K and the
// 48 pairs of gates were computed once per token, not once per stripe.
extern "C" __tile_global__ void delta(bf16* __restrict__ mixed, float* __restrict__ scratch,
                                      float* __restrict__ state, int* __restrict__ sequences,
                                      bf16* __restrict__ out) {
    const int seq = ct::bid().y * 4, lane = ct::bid().x * 16, head = lane / 128;
    const int first = sequences[seq + 1], count = sequences[seq + 2];
    auto addr = offsets<2048>((sequences[seq] * 6144 + lane) * 128);
    auto matrix = reshape<16, 128>(ct::load(aligned(state) + addr));
    for (auto step : ct::irange(0, count)) {
        const int row = first + step, base = row * 4224;
        auto query = ct::load(scratch + offsets<128>(base + head / 3 * 128));
        auto key = ct::load(scratch + offsets<128>(base + 2048 + head / 3 * 128));
        auto value = read_bf<16>(mixed, row * 10240 + 4096 + lane);
        auto forget = ct::load(scratch + offsets<1>(base + 4096 + head));
        auto update = ct::load(scratch + offsets<1>(base + 4144 + head));
        matrix = advance<16, false>(matrix, key, value, forget, update);
        auto result = reshape<16>(ct::sum<1>(matrix * query));
        ct::store(out + offsets<16>(row * 6144 + lane), ct::element_cast<bf16>(result));
    }
    ct::store(aligned(state) + addr, reshape<2048>(matrix));
}

// Prefill and large decode batches amortize normalization and gate computation across
// stripes. Each scratch row holds Q, K, forget, update, then alignment space.
extern "C" __tile_global__ void prepare_delta(bf16* __restrict__ mixed, bf16* __restrict__ gates,
                                              bf16* __restrict__ decay, bf16* __restrict__ bias,
                                              float* __restrict__ scratch) {
    const int row = ct::bid().y, head = ct::bid().x, base = row * 4224;
    const int src = row * 10240 + head * 128;
    auto query = normalize(read_bf<128>(mixed, src)) * 0.08838834764831845f;
    auto key = normalize(read_bf<128>(mixed, src + 2048));
    ct::store(scratch + offsets<128>(base + head * 128), query);
    ct::store(scratch + offsets<128>(base + 2048 + head * 128), key);
    // Three CTAs cover the 48 independent gates in contiguous groups.
    if (head < 3) {
        const int index = head * 16;
        auto rate = -ct::exp(read_aligned<16>(decay, index));
        auto step = read_aligned<16>(gates, row * 96 + index + 48) + read_aligned<16>(bias, index);
        auto update = update_gate(read_aligned<16>(gates, row * 96 + index));
        ct::store(scratch + offsets<16>(base + 4096 + index), forget_gate(rate, step));
        ct::store(scratch + offsets<16>(base + 4144 + index), update);
    }
}

// The 32-row stripe and ordinary pointers preserve the reference reduction
// order while allowing four resident blocks on H20.
extern "C" [[cutile::hint(0, occupancy = 4)]] __tile_global__ void
delta_matrix(bf16* mixed, float* scratch, float* state, int* sequences, bf16* out) {
    const int row = ct::bid().y, lane = ct::bid().x * 32, head = int(ct::bid().x) / 4;
    const int base = row * 4224;
    const int slot = static_cast<int>(ct::load(sequences + offsets<1>(row * 4)));
    auto addr = offsets<4096>((slot * 6144 + lane) * 128);
    auto base_state = aligned(state);
    auto matrix = reshape<32, 128>(ct::load(base_state + addr));
    auto query = ct::load(scratch + offsets<128>(base + head / 3 * 128));
    auto key = ct::load(scratch + offsets<128>(base + 2048 + head / 3 * 128));
    auto forget = ct::load(scratch + offsets<1>(base + 4096 + head));
    auto update = ct::load(scratch + offsets<1>(base + 4144 + head));
    auto value = read_bf<32>(mixed, row * 10240 + 4096 + lane);
    auto next = advance<32, true>(matrix, key, value, forget, update);
    ct::store(base_state + addr, reshape<4096>(next));
    auto result = reshape<32>(ct::sum<1>(next * query));
    ct::store(out + offsets<32>(row * 6144 + lane), ct::element_cast<bf16>(result));
}

extern "C" __tile_global__ void gated_norm(bf16* __restrict__ input, bf16* __restrict__ packed,
                                           bf16* __restrict__ weight, bf16* __restrict__ out) {
    const int row = ct::bid().y, col = ct::bid().x * 128;
    auto data = read_bf<128>(input, row * 6144 + col);
    auto gate = read_bf<128>(packed, row * 16384 + 10240 + col);
    auto normalized = normalize(data, 1.0f / 128) * read_bf<128>(weight, 0);
    auto result = ct::element_cast<bf16>(normalized * gate * sigmoid(gate));
    ct::store(out + offsets<128>(row * 6144 + col), result);
}

// Keep the reduction within one head but share each CTA across eight heads.
extern "C" __tile_global__ void gated_norm8(bf16* __restrict__ input, bf16* __restrict__ packed,
                                            bf16* __restrict__ weight, bf16* __restrict__ out) {
    const int row = ct::bid().y, col = ct::bid().x * 1024;
    auto data = reshape<8, 128>(read_bf<1024>(input, row * 6144 + col));
    auto gate = read_bf<1024>(packed, row * 16384 + 10240 + col);
    auto gamma = read_bf<128>(weight, 0);
    auto scale = ct::rsqrt(ct::sum<1>(data * data) * (1.0f / 128) + 1.e-6f);
    auto norm = reshape<1024>(data * scale * gamma);
    ct::store(out + offsets<1024>(row * 6144 + col), ct::element_cast<bf16>(norm * gate * sigmoid(gate)));
}
