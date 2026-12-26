#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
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
        if (ids_.empty()) {  // first load: allocate memory once
            data_.reserve(vectors.size() * dim_);
            ids_.reserve(vectors.size());
        }
        for (size_t i = 0; i < ids.size(); i++) add(ids[i], vectors[i]);
    }
    // returns (distance, id), closest first
    std::vector<std::pair<float, uint64_t>> search(const std::vector<float>& q, size_t k) const;
    size_t size() const;
    size_t memoryBytes() const {  // heap memory allocated for vectors and ids
        return data_.capacity() * sizeof(float) + ids_.capacity() * sizeof(uint64_t);
    }

private:
    size_t dim_;
    Metric metric_;
    std::vector<float> data_;      // all vectors, back to back
    std::vector<uint64_t> ids_;
};