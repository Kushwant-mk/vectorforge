#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#include "vector_store.hpp"

// .fvecs / .ivecs: each row = int dimension, then that many 4-byte values
template <class T>
std::vector<std::vector<T>> readVecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<T>> rows;
    int dim;
    while (in.read(reinterpret_cast<char*>(&dim), 4)) {
        std::vector<T> row(dim);
        in.read(reinterpret_cast<char*>(row.data()), dim * 4);
        rows.push_back(row);
    }
    return rows;
}

int main() {
    auto base = readVecs<float>("data/sift/sift_base.fvecs");
    auto queries = readVecs<float>("data/sift/sift_query.fvecs");
    auto truth = readVecs<int>("data/sift/sift_groundtruth.ivecs");

    VectorStore store(128, Metric::L2);
    for (size_t i = 0; i < base.size(); i++) store.add(i, base[i]);

    const size_t Q = 100, K = 10;
    size_t hits = 0;
    double ms = 0;
    for (size_t q = 0; q < Q; q++) {
        auto start = std::chrono::steady_clock::now();
        auto result = store.search(queries[q], K);
        auto end = std::chrono::steady_clock::now();
        ms += std::chrono::duration<double, std::milli>(end - start).count();

        std::unordered_set<int> exact(truth[q].begin(), truth[q].begin() + K);
        for (auto& r : result) hits += exact.count(static_cast<int>(r.second));
    }

    std::cout << "vectors: " << store.size() << "\n";
    std::cout << "avg latency: " << ms / Q << " ms\n";
    std::cout << "recall@10: " << double(hits) / (Q * K) << "\n";
}