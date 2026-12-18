#pragma once
#include <stdint.h>
#include <immintrin.h>

// Each worker writes a disjoint set of complete 16-row microtiles. Rotate
// the owners of the longer intervals. Workspace still belongs to the real ith.
struct pa_partition { int64_t begin, end, step; };
static inline pa_partition pa_rows(int64_t rows, int worker, int count, int64_t expert) {
    if (count == 6 && (rows == 512 || rows == 2048)) {
        const int lane = (worker + int(expert % 6)) % 6;
        const int64_t tiles = rows / 16;
        return {16 * (tiles * lane / 6), 16 * (tiles * (lane + 1) / 6), rows == 512 ? 96 : 128};
    }
    const int64_t groups = (rows + 63) / 64;
    const int64_t last = 64 * (groups * (worker + 1) / count);
    return {64 * (groups * worker / count), last < rows ? last : rows, 64};
}

// Sum over eight 32-byte blocks before the horizontal reduction. Only called
// for IQ weights encoded with bias 128 and scales in [1,31]. Each adjacent
// pair sums to [-256,254], so maddubs has no saturation, and even the full
// correction fits in int32. The order of floating-point operations is unchanged.
static inline int32_t pa_bias32(const uint8_t *q, const int32_t *scales) {
    __m256i sum = _mm256_setzero_si256();
    for (int s = 0; s < 8; ++s) {
        const __m256i raw = _mm256_loadu_si256((const __m256i *)(q + s * 32));
        const __m256i w = _mm256_sub_epi8(raw, _mm256_set1_epi8(-128));
        const __m256i pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), w);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16((short)scales[s])));
    }
    const __m128i p = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum,1));
    const __m128i h = _mm_hadd_epi32(p,p);
    return 128 * _mm_cvtsi128_si32(_mm_hadd_epi32(h,h));
}
