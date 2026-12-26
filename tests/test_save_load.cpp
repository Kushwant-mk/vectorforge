#include <iostream>
#include <random>
#include "hnsw.hpp"

// builds an index, saves it, loads it back and compares every answer
int main() {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> uni(0, 1);
    auto randomVector = [&] {
        std::vector<float> v(16);
        for (float& x : v) x = uni(rng);
        return v;
    };

    HNSW original(16, Metric::L2);
    for (int i = 0; i < 2000; i++) original.add(i, randomVector());

    original.save("/tmp/test.hnsw");
    HNSW loaded = HNSW::load("/tmp/test.hnsw");

    bool ok = loaded.size() == original.size();
    for (int i = 0; i < 100; i++) {
        auto q = randomVector();
        ok = ok && original.search(q, 10, 50) == loaded.search(q, 10, 50);
    }

    // inserting after a load must also give the same results
    for (int i = 2000; i < 2200; i++) {
        auto v = randomVector();
        original.add(i, v);
        loaded.add(i, v);
    }
    for (int i = 0; i < 100; i++) {
        auto q = randomVector();
        ok = ok && original.search(q, 10, 50) == loaded.search(q, 10, 50);
    }

    std::cout << (ok ? "PASS" : "FAIL") << ": save/load\n";
    return ok ? 0 : 1;
}