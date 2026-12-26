#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

enum class Metric { L2, Dot, Cosine };

class VectorStore {
public:
    VectorStore(size_t dim, Metric metric);
    void add(uint64_t id, const std::vector<float>& v);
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