#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "vector_store.hpp"  // for Metric

class HNSW {
public:
    HNSW(size_t dim, Metric metric, size_t M = 16, size_t efConstruction = 200);
    void add(uint64_t id, const std::vector<float>& v);
    // bulk insertion and graph construction
    void addBatch(const std::vector<uint64_t>& ids, const std::vector<std::vector<float>>& vectors) {
        if (ids.size() != vectors.size()) throw std::invalid_argument("ids and vectors differ in count");
        for (const auto& v : vectors)  // check everything before changing anything
            if (v.size() != dim_) throw std::invalid_argument("wrong dimension");
        std::unordered_set<uint64_t> fresh;
        for (uint64_t id : ids)
            if (seen_.count(id) || !fresh.insert(id).second) throw std::invalid_argument("duplicate id");
        if (ids_.empty()) {  // first load: allocate memory once
            data_.reserve(vectors.size() * dim_);
            ids_.reserve(vectors.size());
        }
        for (size_t i = 0; i < ids.size(); i++) add(ids[i], vectors[i]);
    }
    std::vector<std::pair<float, uint64_t>> search(const std::vector<float>& q,
                                                   size_t k, size_t efSearch) const;
    // Top-K among the ids for which allow(id) is true: search, drop the rest,
    // and search wider until k are left or everything has been looked at
    std::vector<std::pair<float, uint64_t>> searchFiltered(
        const std::vector<float>& q, size_t k, size_t efSearch,
        const std::function<bool(uint64_t)>& allow) const {
        for (size_t ef = std::max({efSearch, k, size_t(1)});; ef *= 4) {
            std::vector<std::pair<float, uint64_t>> kept;
            for (const auto& r : search(q, ef, ef))
                if (kept.size() < k && allow(r.second)) kept.push_back(r);
            if (kept.size() == k || ef >= size()) return kept;
        }
    }
    // delete a vector; returns false if the id is not there
    bool remove(uint64_t id);
    // replace the vector stored under an existing id
    void update(uint64_t id, const std::vector<float>& v) {
        if (v.size() != dim_) throw std::invalid_argument("wrong dimension");  // before removing
        if (!remove(id)) throw std::invalid_argument("unknown id");
        add(id, v);
    }
    size_t size() const;
    size_t memoryBytes() const {  // vectors, ids, graph links and visit marks
        size_t bytes = data_.capacity() * sizeof(float) + ids_.capacity() * sizeof(uint64_t) +
                       visited_.capacity() * sizeof(uint32_t) + deleted_.capacity() + links_.capacity() * sizeof(links_[0]);
        bytes += seen_.bucket_count() * sizeof(void*) + seen_.size() * 3 * sizeof(void*);
        for (const auto& node : links_) {
            bytes += node.capacity() * sizeof(std::vector<int>);
            for (const auto& layer : node) bytes += layer.capacity() * sizeof(int);
        }
        return bytes;
    }
    void save(const std::string& path) const;
    static HNSW load(const std::string& path);

private:
    using Pair = std::pair<float, int>;  // (distance, node)

    float distance(const float* a, const float* b) const;
    int randomLevel();
    std::vector<Pair> searchLayer(const float* q, int entry, size_t ef, int layer) const;
    std::vector<int> selectNeighbours(const std::vector<Pair>& candidates, size_t m) const;

    size_t dim_, M_, efConstruction_;
    Metric metric_;
    std::vector<float> data_;
    std::vector<uint64_t> ids_;
    std::unordered_map<uint64_t, int> seen_;  // live ids -> node
    std::vector<char> deleted_;               // deleted_[node] is 1 once removed
    std::vector<std::vector<std::vector<int>>> links_;  // [node][layer]
    int entry_ = -1;
    int maxLevel_ = -1;
    std::mt19937 rng_{42};  // fixed seed: reproducible results

    // node i was visited in the current search if visited_[i] == stamp_
    mutable std::vector<uint32_t> visited_;
    mutable uint32_t stamp_ = 0;
};
