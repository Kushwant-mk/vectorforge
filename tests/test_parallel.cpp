#include <iostream>
#include <random>
#include <string>
#include "hnsw.hpp"

static int failures = 0;

static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << "\n";
        failures++;
    }
}

int main() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> uni(0, 1);
    auto randomVector = [&] {
        std::vector<float> v(16);
        for (float& x : v) x = uni(rng);
        return v;
    };

    HNSW index(16, Metric::L2);
    VectorStore exact(16, Metric::L2);
    for (int i = 0; i < 3000; i++) {
        auto v = randomVector();
        index.add(i, v);
        exact.add(i, v);
    }
    std::vector<std::vector<float>> queries;
    for (int i = 0; i < 500; i++) queries.push_back(randomVector());

    // threads must give the same answers as one query at a time
    auto together = index.searchBatch(queries, 10, 50, 4);
    bool same = true;
    for (size_t i = 0; i < queries.size(); i++) same = same && together[i] == index.search(queries[i], 10, 50);
    check(same, "parallel search matches sequential");

    // a rare filter must give the exact answer
    auto rare = [](uint64_t id) { return id % 500 == 0; };
    check(index.searchFiltered(queries[0], 3, 10, rare) == exact.searchFiltered(queries[0], 3, rare),
          "rare filter is exact");

    // compact drops deleted nodes and frees memory
    for (int i = 0; i < 2000; i++) index.remove(i);
    size_t before = index.memoryBytes();
    index.compact();
    check(index.size() == 1000, "size after compact");
    check(index.memoryBytes() < before, "compact frees memory");
    bool live = true;
    for (const auto& q : queries)
        for (const auto& r : index.search(q, 10, 50)) live = live && r.second >= 2000;
    check(live, "only live ids after compact");

    if (failures == 0) std::cout << "PASS: parallel, rare filter, compact\n";
    return failures == 0 ? 0 : 1;
}
