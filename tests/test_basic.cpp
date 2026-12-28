#include <iostream>
#include <stdexcept>
#include "hnsw.hpp"
#include "ivf.hpp"
#include "vector_store.hpp"

static int failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::cout << "FAIL: " << what << "\n";
        failures++;
    }
}

template <class F>
static bool throws(F action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// adds three 2-d points, then checks ranking and bad input
template <class Index, class Search>
static void testIndex(Index& index, Search search, uint64_t expected) {
    index.addBatch({1, 2, 3}, {{1, 0}, {0, 1}, {5, 5}});
    auto result = search(index, std::vector<float>{1, 0.1f}, 10);
    check(result.size() == 3, "k larger than size returns everything");
    check(!result.empty() && result[0].second == expected, "closest result");
    check(search(index, std::vector<float>{1, 0}, 0).empty(), "k = 0 returns nothing");
    check(throws([&] { index.add(1, {2, 2}); }), "duplicate id rejected");
    check(throws([&] { index.addBatch({7, 7}, {{2, 2}, {3, 3}}); }), "duplicate inside a batch");
    check(throws([&] { index.addBatch({8, 1}, {{2, 2}, {3, 3}}); }), "duplicate of a stored id");
    check(throws([&] { index.add(9, {1}); }), "wrong dimension rejected");
    check(index.size() == 3, "rejected input adds nothing");
}

int main() {
    auto flat = [](VectorStore& s, const std::vector<float>& q, size_t k) { return s.search(q, k); };
    auto graph = [](HNSW& s, const std::vector<float>& q, size_t k) { return s.search(q, k, 10); };
    auto lists = [](IVF& s, const std::vector<float>& q, size_t k) { return s.search(q, k, 2); };

    // closest to (1, 0.1): point 1 for L2 and cosine, point 3 for dot
    for (Metric metric : {Metric::L2, Metric::Cosine, Metric::Dot}) {
        uint64_t expected = metric == Metric::Dot ? 3 : 1;
        VectorStore store(2, metric);
        testIndex(store, flat, expected);
        HNSW hnsw(2, metric);
        testIndex(hnsw, graph, expected);
        IVF ivf(2, metric, 2);
        testIndex(ivf, lists, expected);
    }
    check(throws([] { HNSW bad(2, Metric::L2, 1); }), "M < 2 rejected");

    // filtered search: points on a line, only some ids allowed
    VectorStore line(1, Metric::L2);
    HNSW lineGraph(1, Metric::L2);
    for (int i = 0; i < 2000; i++) {
        line.add(i, {float(i)});
        lineGraph.add(i, {float(i)});
    }
    auto even = [](uint64_t id) { return id % 2 == 0; };
    auto one = [](uint64_t id) { return id == 1999; };  // far from the query
    auto none = [](uint64_t) { return false; };
    auto exact = line.searchFiltered({10.2f}, 3, even);
    check(exact.size() == 3 && exact[0].second == 10 && exact[1].second == 12, "exact filter");
    check(lineGraph.searchFiltered({10.2f}, 3, 10, even) == exact, "HNSW filter matches exact");
    check(lineGraph.searchFiltered({10.2f}, 3, 10, one).size() == 1, "rare match is still found");
    check(lineGraph.searchFiltered({10.2f}, 3, 10, none).empty(), "no match gives nothing");

    if (failures == 0) std::cout << "PASS: basic\n";
    return failures == 0 ? 0 : 1;
}
