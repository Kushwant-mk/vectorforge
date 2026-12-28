#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include "hnsw.hpp"
#include "ivf.hpp"
#include "vector_store.hpp"

static int failures = 0;

static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << "\n";
        failures++;
    }
}

using Results = std::vector<std::pair<float, uint64_t>>;

static std::mt19937 rng(3);

static std::vector<float> randomVector() {
    std::uniform_real_distribution<float> uni(0, 1);
    std::vector<float> v(16);
    for (float& x : v) x = uni(rng);
    return v;
}

// fill, delete the even ids, update one: results must follow
template <class Index, class Search>
static void testIndex(const std::string& name, Index& index, Search search) {
    std::vector<uint64_t> ids;
    std::vector<std::vector<float>> data;
    for (int i = 0; i < 1000; i++) {
        ids.push_back(i);
        data.push_back(randomVector());
    }
    index.addBatch(ids, data);
    VectorStore truth(16, Metric::L2);  // holds only what should survive
    for (int i = 1; i < 1000; i += 2) truth.add(i, data[i]);

    bool removed = true;
    for (int i = 0; i < 1000; i += 2) removed = index.remove(i) && removed;
    check(removed, name + ": remove");
    check(!index.remove(0), name + ": removing twice");
    check(index.size() == 500, name + ": size after removing");

    size_t hits = 0;
    bool noDeleted = true, fullLists = true;
    for (int i = 0; i < 100; i++) {
        auto q = randomVector();
        Results found = search(index, q, 10), exact = truth.search(q, 10);
        fullLists = fullLists && found.size() == 10;
        for (const auto& f : found) {
            noDeleted = noDeleted && f.second % 2 == 1;
            for (const auto& e : exact) hits += f.second == e.second;
        }
    }
    check(noDeleted, name + ": deleted ids never returned");
    check(fullLists, name + ": still returns k results");
    check(hits >= 900, name + ": recall after deleting");

    std::vector<float> far(16, 9.0f);
    index.update(1, far);
    check(search(index, far, 1)[0].second == 1, name + ": update moves the vector");
    check(index.size() == 500, name + ": size after update");
    index.add(0, data[0]);  // a deleted id can be used again
    check(search(index, data[0], 1)[0].second == 0, name + ": id reused");

    bool threw = false;
    try {
        index.update(4, data[4]);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, name + ": update of an unknown id");
}

int main() {
    auto flat = [](VectorStore& s, const std::vector<float>& q, size_t k) { return s.search(q, k); };
    auto graph = [](HNSW& s, const std::vector<float>& q, size_t k) { return s.search(q, k, 100); };
    auto lists = [](IVF& s, const std::vector<float>& q, size_t k) { return s.search(q, k, 20); };

    VectorStore store(16, Metric::L2);
    testIndex("brute", store, flat);
    HNSW hnsw(16, Metric::L2);
    testIndex("hnsw", hnsw, graph);
    IVF ivf(16, Metric::L2, 30);
    testIndex("ivf", ivf, lists);

    // deletions survive save and load
    hnsw.save("/tmp/deleted.hnsw");
    HNSW hnswLoaded = HNSW::load("/tmp/deleted.hnsw");
    ivf.save("/tmp/deleted.ivf");
    IVF ivfLoaded = IVF::load("/tmp/deleted.ivf");
    check(hnswLoaded.size() == hnsw.size() && ivfLoaded.size() == ivf.size(), "size after load");
    bool same = true;
    for (int i = 0; i < 100; i++) {
        auto q = randomVector();
        same = same && hnswLoaded.search(q, 10, 50) == hnsw.search(q, 10, 50);
        same = same && ivfLoaded.search(q, 10, 5) == ivf.search(q, 10, 5);
    }
    check(same, "same results after load");

    // an index with everything deleted can still be searched and refilled
    HNSW small(2, Metric::L2);
    small.addBatch({1, 2}, {{0, 0}, {1, 1}});
    small.remove(1);
    small.remove(2);
    check(small.search({0, 0}, 5, 10).empty(), "all deleted");
    small.add(3, {2, 2});
    check(small.search({0, 0}, 5, 10).size() == 1, "add after deleting everything");

    if (failures == 0) std::cout << "PASS: delete and update\n";
    return failures == 0 ? 0 : 1;
}
