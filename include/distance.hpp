#pragma once
#include <cmath>
#include <cstddef>
#include <vector>
#include "vector_store.hpp"  // for Metric

// shared maths: smaller distance always means "more similar"
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

// add up the 8 floats held in one AVX register
inline float sum8(__m256 v) {
    __m128 four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    __m128 one = _mm_add_ss(two, _mm_shuffle_ps(two, two, 1));
    return _mm_cvtss_f32(one);
}

// squared L2, 16 numbers per step (two registers of 8)
inline float l2sq(const float* a, const float* b, size_t dim) {
    __m256 first = _mm256_setzero_ps(), second = _mm256_setzero_ps();
    size_t j = 0;
    for (; j + 16 <= dim; j += 16) {
        __m256 x = _mm256_sub_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j));
        __m256 y = _mm256_sub_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8));
        first = _mm256_fmadd_ps(x, x, first);  // first += x * x
        second = _mm256_fmadd_ps(y, y, second);
    }
    float d = sum8(_mm256_add_ps(first, second));
    for (; j < dim; j++) d += (a[j] - b[j]) * (a[j] - b[j]);  // leftovers
    return d;
}

inline float dotProduct(const float* a, const float* b, size_t dim) {
    __m256 first = _mm256_setzero_ps(), second = _mm256_setzero_ps();
    size_t j = 0;
    for (; j + 16 <= dim; j += 16) {
        first = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), first);
        second = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), second);
    }
    float d = sum8(_mm256_add_ps(first, second));
    for (; j < dim; j++) d += a[j] * b[j];
    return d;
}

#else  // plain C++ for processors without AVX2

inline float l2sq(const float* a, const float* b, size_t dim) {
    float d = 0;
    for (size_t j = 0; j < dim; j++) d += (a[j] - b[j]) * (a[j] - b[j]);
    return d;
}

inline float dotProduct(const float* a, const float* b, size_t dim) {
    float d = 0;
    for (size_t j = 0; j < dim; j++) d += a[j] * b[j];
    return d;
}

#endif

inline float metricDistance(Metric metric, const float* a, const float* b, size_t dim) {
    if (metric == Metric::L2) return l2sq(a, b, dim);
    if (metric == Metric::Dot) return -dotProduct(a, b, dim);
    return 1 - dotProduct(a, b, dim);  // cosine: inputs are already length 1
}

inline void normaliseVector(std::vector<float>& x) {
    float len = std::sqrt(dotProduct(x.data(), x.data(), x.size()));
    if (len > 0)
        for (float& val : x) val /= len;
}
