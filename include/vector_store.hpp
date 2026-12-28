#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

enum class Metric { L2, Dot, Cosine };

class VectorStore {
public:
    VectorStore(size_t dim, Metric metric);
    void add(uint64_t id, const std::vector<float>& v);
    // bulk insertion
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
    // returns (distance, id), closest first
    std::vector<std::pair<float, uint64_t>> search(const std::vector<float>& q, size_t k) const;
    // exact Top-K among the ids for which allow(id) is true
    std::vector<std::pair<float, uint64_t>> searchFiltered(
        const std::vector<float>& q, size_t k, const std::function<bool(uint64_t)>& allow) const;
    // delete a vector; returns false if the id is not there
    bool remove(uint64_t id);
    // replace the vector stored under an existing id
    void update(uint64_t id, const std::vector<float>& v) {
        if (v.size() != dim_) throw std::invalid_argument("wrong dimension");  // before removing
        if (!remove(id)) throw std::invalid_argument("unknown id");
        add(id, v);
    }
    size_t size() const;
    size_t memoryBytes() const {  // vectors, ids and (approximately) the id set
        return data_.capacity() * sizeof(float) + ids_.capacity() * sizeof(uint64_t) +
               seen_.bucket_count() * sizeof(void*) + seen_.size() * 3 * sizeof(void*);
    }

private:
    size_t dim_;
    Metric metric_;
    std::vector<float> data_;      // all vectors, back to back
    std::vector<uint64_t> ids_;
    std::unordered_map<uint64_t, size_t> seen_;  // id -> position in ids_
};
