#pragma once
#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>
#include "vector_store.hpp"  // for Metric

class IVF {
public:
    IVF(size_t dim, Metric metric, size_t nlist);
    // learn the cluster centres with k-means (call once, before add)
    void train(const std::vector<std::vector<float>>& vectors, size_t iterations = 10);
    void add(uint64_t id, const std::vector<float>& v);
    std::vector<std::pair<float, uint64_t>> search(const std::vector<float>& q,
                                                   size_t k, size_t nprobe) const;
    size_t size() const;
    size_t memoryBytes() const {  // centres, lists and (approximately) the id set
        size_t bytes = centres_.capacity() * sizeof(float);
        for (const auto& list : listData_) bytes += list.capacity() * sizeof(float);
        for (const auto& list : listIds_) bytes += list.capacity() * sizeof(uint64_t);
        bytes += seen_.bucket_count() * sizeof(void*) + seen_.size() * 2 * sizeof(void*);
        return bytes;
    }

private:
    size_t nearestCentre(const float* v) const;

    size_t dim_, nlist_;
    Metric metric_;
    std::vector<float> centres_;                  // nlist_ centres, back to back
    std::vector<std::vector<float>> listData_;    // vectors of each cluster
    std::vector<std::vector<uint64_t>> listIds_;  // their ids
    std::unordered_set<uint64_t> seen_;           // rejects duplicate ids
};