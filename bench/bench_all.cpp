#include <cmath>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>
#include <fstream>
#include "common.hpp"
#include "hnsw.hpp"
#include "ivf.hpp"
#include "vector_store.hpp"

using Results = std::vector<std::pair<float, uint64_t>>;

int main(int argc, char** argv) {
    const size_t N = argc > 1 ? std::stoul(argv[1]) : 10000;
    const size_t Q = 1000, K = 10;
    auto base = readVecs("data/sift/sift_base.fvecs", N);
    auto queries = readVecs("data/sift/sift_query.fvecs", Q);

    std::ofstream csv("results/results_" + std::to_string(N) + ".csv");
    if (!csv) throw std::runtime_error("create the results folder first");
    csv << "n,algorithm,param,recall,latency_ms,build_s,memory_mb,speedup\n";

    std::vector<std::unordered_set<uint64_t>> truth(queries.size());
    double bruteMs = 0;

    // runs every query, returns after writing one CSV row
    auto measure = [&](const std::string& name, size_t param, double build, size_t bytes, auto search) {
        size_t hits = 0;
        double ms = 0;
        for (size_t q = 0; q < queries.size(); q++) {
            auto start = Clock::now();
            Results result = search(queries[q]);
            ms += seconds(start) * 1000;
            if (name == "brute") for (auto& r : result) truth[q].insert(r.second);
            for (auto& r : result) hits += truth[q].count(r.second);
        }
        ms /= queries.size();
        if (name == "brute") bruteMs = ms;
        double recall = double(hits) / (queries.size() * K);
        double mb = bytes / (1024.0 * 1024.0);
        csv << base.size() << ',' << name << ',' << param << ',' << recall << ',' << ms << ','
            << build << ',' << mb << ',' << bruteMs / ms << '\n';
        std::cout << name << " " << param << "  recall " << recall << "  " << ms << " ms  "
                  << mb << " MB  build " << build << " s" << std::endl;
    };

    {   // brute force first: it also produces the ground truth
        auto start = Clock::now();
        VectorStore store(128, Metric::L2);
        for (size_t i = 0; i < base.size(); i++) store.add(i, base[i]);
        double build = seconds(start);
        measure("brute", 0, build, store.memoryBytes(),
                [&](const std::vector<float>& q) { return store.search(q, K); });
    }
    {
        auto start = Clock::now();
        HNSW index(128, Metric::L2);
        for (size_t i = 0; i < base.size(); i++) index.add(i, base[i]);
        double build = seconds(start);
        for (size_t ef : {10, 20, 50, 100, 200})
            measure("hnsw", ef, build, index.memoryBytes(),
                    [&](const std::vector<float>& q) { return index.search(q, K, ef); });
    }
    {
        size_t nlist = static_cast<size_t>(std::sqrt(static_cast<double>(base.size())));
        auto start = Clock::now();
        IVF index(128, Metric::L2, nlist);
        index.train(base);
        for (size_t i = 0; i < base.size(); i++) index.add(i, base[i]);
        double build = seconds(start);
        for (size_t nprobe : {1, 2, 5, 10, 20, 50})
            measure("ivf", nprobe, build, index.memoryBytes(),
                    [&](const std::vector<float>& q) { return index.search(q, K, nprobe); });
    }
}
