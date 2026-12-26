#pragma once
#include <cmath>
#include <cstddef>
#include <vector>
#include "vector_store.hpp"  // for Metric

// shared maths: smaller distance always means "more similar"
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