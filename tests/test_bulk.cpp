#include <iostream>
#include <random>
#include <stdexcept>
#include "hnsw.hpp"
#include "ivf.hpp"
#include "vector_store.hpp"

// bulk insert must give the same answers as inserting one by one
int main() {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> uni(0, 1);
    std::vector<uint64_t> ids;
    std::vector<std::vector<float>> data;
    for (int i = 0; i < 1000; i++) {
        ids.push_back(i);
        std::vector<float> v(16);
        for (float& x : v) x = uni(rng);
        data.push_back(v);
    }

    VectorStore s1(16, Metric::L2), s2(16, Metric::L2);
    HNSW h1(16, Metric::L2), h2(16, Metric::L2);
    IVF f1(16, Metric::L2, 30), f2(16, Metric::L2, 30);
    f1.train(data);
    for (size_t i = 0; i < ids.size(); i++) {
        s1.add(ids[i], data[i]);
        h1.add(ids[i], data[i]);
        f1.add(ids[i], data[i]);
    }
    s2.addBatch(ids, data);
    h2.addBatch(ids, data);
    f2.addBatch(ids, data);

    bool ok = true;
    for (int i = 0; i < 100; i++) {
        const auto& q = data[i];
        ok = ok && s1.search(q, 10) == s2.search(q, 10);
        ok = ok && h1.search(q, 10, 50) == h2.search(q, 10, 50);
        ok = ok && f1.search(q, 10, 5) == f2.search(q, 10, 5);
    }

    // a bad batch must be rejected without adding anything
    try {
        s2.addBatch({5000, 5001}, {data[0], {1.0f}});
        ok = false;
    } catch (const std::invalid_argument&) {
        ok = ok && s2.size() == ids.size();
    }

    std::cout << (ok ? "PASS" : "FAIL") << ": bulk insert\n";
    return ok ? 0 : 1;
}