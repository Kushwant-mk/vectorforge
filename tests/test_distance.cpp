#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "distance.hpp"

// the fast distance functions must agree with a simple loop, for any length
int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uni(-1, 1);
    for (size_t dim = 1; dim <= 400; dim++) {
        std::vector<float> a(dim), b(dim);
        double l2 = 0, dot = 0;
        for (size_t j = 0; j < dim; j++) {
            a[j] = uni(rng);
            b[j] = uni(rng);
            l2 += double(a[j] - b[j]) * (a[j] - b[j]);
            dot += double(a[j]) * b[j];
        }
        double errorL2 = std::fabs(l2sq(a.data(), b.data(), dim) - l2);
        double errorDot = std::fabs(dotProduct(a.data(), b.data(), dim) - dot);
        if (errorL2 > 1e-3 || errorDot > 1e-3) {
            std::cout << "FAIL: distance at dimension " << dim << "\n";
            return 1;
        }
    }
    std::cout << "PASS: distance\n";
    return 0;
}
