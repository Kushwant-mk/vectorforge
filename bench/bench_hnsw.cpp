#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#include "hnsw.hpp"
#include "vector_store.hpp"

// .fvecs: each row = int dimension, then that many floats
std::vector<std::vector<float>> readVecs(const std::string& path, size_t limit) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<float>> rows;
    int dim;
    while (rows.size() < limit && in.read(reinterpret_cast<char*>(&dim), 4)) {
        std::vector<float> row(dim);
        in.read(reinterpret_cast<char*>(row.data()), dim * 4);
        rows.push_back(row);
    }
    return rows;
}

double msSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

int main(int argc, char** argv) {
    const size_t N = argc > 1 ? std::stoul(argv[1]) : 10000;
    const size_t Q = 100, K = 10;
    auto base = readVecs("data/sift/sift_base.fvecs", N);
    auto queries = readVecs("data/sift/sift_query.fvecs", Q);

    VectorStore exact(128, Metric::L2);
    HNSW index(128, Metric::L2);
    for (size_t i = 0; i < base.size(); i++) exact.add(i, base[i]);

    auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < base.size(); i++) index.add(i, base[i]);
    std::cout << "vectors: " << index.size() << "\nbuild: " << msSince(start) / 1000 << " s\n";

    // ground truth from brute force (works for any subset size)
    std::vector<std::unordered_set<uint64_t>> truth(Q);
    double bruteMs = 0;
    for (size_t q = 0; q < Q; q++) {
        start = std::chrono::steady_clock::now();
        auto result = exact.search(queries[q], K);
        bruteMs += msSince(start);
        for (auto& r : result) truth[q].insert(r.second);
    }
    std::cout << "brute force: " << bruteMs / Q << " ms\n";

    for (size_t ef : {10, 50, 100, 200}) {
        size_t hits = 0;
        double ms = 0;
        for (size_t q = 0; q < Q; q++) {
            start = std::chrono::steady_clock::now();
            auto result = index.search(queries[q], K, ef);
            ms += msSince(start);
            for (auto& r : result) hits += truth[q].count(r.second);
        }
        std::cout << "ef=" << ef << "  recall@10: " << double(hits) / (Q * K)
                  << "  latency: " << ms / Q << " ms  speedup: " << bruteMs / ms << "x\n";
    }
}