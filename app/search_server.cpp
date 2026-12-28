// Paper search backend: reads query vectors from stdin, prints the closest papers.
#include <algorithm>
#include <cctype>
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

static std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// lower-case titles, one per paper (the metadata we filter on)
static std::vector<std::string> readTitles(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<std::string> titles;
    std::string line;
    while (std::getline(in, line)) titles.push_back(lower(line.substr(0, line.find('\t'))));
    return titles;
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
        std::vector<std::string> titles = readTitles("data/papers/papers.tsv");
        if (titles.size() != data.size()) throw std::runtime_error("papers.tsv does not match the vectors");
        std::cout << "READY " << dim << std::endl;

        std::vector<float> query(dim);
        std::string word;  // title filter, "-" means no filter
        while (std::cin >> word) {
            for (float& x : query)
                if (!(std::cin >> x)) return 0;  // input closed

            auto allow = [&](uint64_t id) {
                return word == "-" || titles[id].find(lower(word)) != std::string::npos;
            };

            auto start = std::chrono::steady_clock::now();
            auto found = index.searchFiltered(query, kTop, 100, allow);
            double hnswMs = millisecondsSince(start);

            start = std::chrono::steady_clock::now();
            auto truth = exact.searchFiltered(query, kTop, allow);
            double exactMs = millisecondsSince(start);

            size_t same = 0;
            for (const auto& f : found)
                for (const auto& t : truth) same += f.second == t.second;

            // one summary line, then one line per result
            std::cout << found.size() << ' ' << same << ' ' << hnswMs << ' ' << exactMs << '\n';
            for (const auto& [distance, id] : found) std::cout << id << ' ' << 1 - distance << '\n';
            std::cout.flush();
        }
        return 0;  // input closed
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
