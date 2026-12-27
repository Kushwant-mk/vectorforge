#include <iostream>
#include <random>
#include <stdexcept>
#include "hnsw.hpp"
#include "ivf.hpp"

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

    // the same checks for IVF
    IVF ivf(16, Metric::Cosine, 20);
    std::vector<uint64_t> ids;
    std::vector<std::vector<float>> data;
    for (int i = 0; i < 2000; i++) {
        ids.push_back(i);
        data.push_back(randomVector());
    }
    ivf.addBatch(ids, data);
    ivf.save("/tmp/test.ivf");
    IVF ivfLoaded = IVF::load("/tmp/test.ivf");
    ok = ok && ivfLoaded.size() == ivf.size();
    for (int i = 0; i < 100; i++) {
        auto q = randomVector();
        ok = ok && ivf.search(q, 10, 5) == ivfLoaded.search(q, 10, 5);
    }

    // a loaded index still rejects ids it already holds
    try {
        ivfLoaded.add(0, data[0]);
        ok = false;
    } catch (const std::invalid_argument&) {
    }

    // loading the wrong kind of file must fail
    try {
        IVF::load("/tmp/test.hnsw");
        ok = false;
    } catch (const std::runtime_error&) {
    }

    std::cout << (ok ? "PASS" : "FAIL") << ": save/load\n";
    return ok ? 0 : 1;
}
