// How do the index settings change recall, latency, build time and memory?
#include <iostream>
#include <unordered_set>
#include "common.hpp"
#include "hnsw.hpp"
#include "ivf.hpp"
#include "vector_store.hpp"

static const size_t kTop = 10;

int main(int argc, char** argv) {
    const size_t N = argc > 1 ? std::stoul(argv[1]) : 100000;
    auto base = readVecs("data/sift/sift_base.fvecs", N);
    auto queries = readVecs("data/sift/sift_query.fvecs", 1000);
    std::vector<uint64_t> ids(base.size());
    for (size_t i = 0; i < ids.size(); i++) ids[i] = i;

    // ground truth from brute force
    std::vector<std::unordered_set<uint64_t>> truth(queries.size());
    {
        VectorStore exact(128, Metric::L2);
        exact.addBatch(ids, base);
        for (size_t q = 0; q < queries.size(); q++)
            for (const auto& r : exact.search(queries[q], kTop)) truth[q].insert(r.second);
    }

    std::ofstream csv("results/params.csv");
    if (!csv) throw std::runtime_error("create the results folder first");
    csv << "n,index,setting,value,search_param,recall,latency_ms,build_s,memory_mb\n";

    auto measure = [&](const std::string& index, const std::string& setting, size_t value,
                       size_t param, double build, size_t bytes, auto search) {
        size_t hits = 0;
        double total = 0;
        for (size_t q = 0; q < queries.size(); q++) {
            auto start = Clock::now();
            auto found = search(queries[q]);
            total += seconds(start);
            for (const auto& r : found) hits += truth[q].count(r.second);
        }
        double recall = double(hits) / (queries.size() * kTop);
        double ms = total * 1000 / queries.size();
        double mb = bytes / (1024.0 * 1024.0);
        csv << base.size() << ',' << index << ',' << setting << ',' << value << ',' << param << ','
            << recall << ',' << ms << ',' << build << ',' << mb << std::endl;
        std::cout << index << ' ' << setting << '=' << value << " search=" << param
                  << "  recall " << recall << "  " << ms << " ms  build " << build << " s" << std::endl;
    };

    // HNSW: change one setting at a time, keeping the other at its default
    auto runHnsw = [&](const std::string& setting, size_t value, size_t M, size_t efConstruction) {
        auto start = Clock::now();
        HNSW index(128, Metric::L2, M, efConstruction);
        index.addBatch(ids, base);
        double build = seconds(start);
        for (size_t ef : {10, 20, 50, 100, 200})
            measure("hnsw", setting, value, ef, build, index.memoryBytes(),
                    [&](const std::vector<float>& q) { return index.search(q, kTop, ef); });
    };
    for (size_t M : {8, 16, 32}) runHnsw("M", M, M, 200);
    for (size_t efc : {50, 100, 400}) runHnsw("efConstruction", efc, 16, efc);

    // IVF: number of clusters
    for (size_t nlist : {100, 316, 1000}) {
        auto start = Clock::now();
        IVF index(128, Metric::L2, nlist);
        index.addBatch(ids, base);  // trains, then adds
        double build = seconds(start);
        for (size_t nprobe : {1, 2, 5, 10, 20, 50})
            measure("ivf", "nlist", nlist, nprobe, build, index.memoryBytes(),
                    [&](const std::vector<float>& q) { return index.search(q, kTop, nprobe); });
    }
}
