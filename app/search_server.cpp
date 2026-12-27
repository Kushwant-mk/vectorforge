// Paper search backend: reads query vectors from stdin, prints the closest papers.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "hnsw.hpp"
#include "vector_store.hpp"

static const std::string kVectors = "data/papers/vectors.fvecs";
static const std::string kIndex = "data/papers/index.hnsw";
static const size_t kTop = 5;

static std::vector<std::vector<float>> readFvecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path + " (run app/prepare.py first)");
    std::vector<std::vector<float>> out;
    int32_t dim = 0;
    while (in.read(reinterpret_cast<char*>(&dim), sizeof(dim))) {
        std::vector<float> v(dim);
        if (!in.read(reinterpret_cast<char*>(v.data()), dim * sizeof(float)))
            throw std::runtime_error(path + " is truncated");
        out.push_back(v);
    }
    if (out.empty()) throw std::runtime_error(path + " is empty");
    return out;
}

// load the saved index, or build and save it on the first run
static HNSW openIndex(const std::vector<uint64_t>& ids, const std::vector<std::vector<float>>& data) {
    if (std::ifstream(kIndex)) {
        HNSW saved = HNSW::load(kIndex);
        if (saved.size() == data.size()) return saved;
    }
    std::cerr << "Building index for " << data.size() << " papers (first run only)...\n";
    HNSW index(data[0].size(), Metric::Cosine);
    index.addBatch(ids, data);
    index.save(kIndex);
    return index;
}

static double millisecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

int main() {
    try {
        std::vector<std::vector<float>> data = readFvecs(kVectors);
        std::vector<uint64_t> ids(data.size());
        for (size_t i = 0; i < ids.size(); i++) ids[i] = i;  // id = line number in papers.tsv

        size_t dim = data[0].size();
        VectorStore exact(dim, Metric::Cosine);  // brute force, for comparison
        exact.addBatch(ids, data);
        HNSW index = openIndex(ids, data);
        std::cout << "READY " << dim << std::endl;

        std::vector<float> query(dim);
        while (true) {
            for (float& x : query)
                if (!(std::cin >> x)) return 0;  // input closed

            auto start = std::chrono::steady_clock::now();
            auto found = index.search(query, kTop, 100);
            double hnswMs = millisecondsSince(start);

            start = std::chrono::steady_clock::now();
            auto truth = exact.search(query, kTop);
            double exactMs = millisecondsSince(start);

            size_t same = 0;
            for (const auto& f : found)
                for (const auto& t : truth) same += f.second == t.second;

            // one summary line, then one line per result
            std::cout << found.size() << ' ' << same << ' ' << hnswMs << ' ' << exactMs << '\n';
            for (const auto& [distance, id] : found) std::cout << id << ' ' << 1 - distance << '\n';
            std::cout.flush();
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}