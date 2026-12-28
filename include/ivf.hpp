#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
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
    // bulk insertion, training the clusters first if needed
    void addBatch(const std::vector<uint64_t>& ids, const std::vector<std::vector<float>>& vectors) {
        if (ids.size() != vectors.size()) throw std::invalid_argument("ids and vectors differ in count");
        for (const auto& v : vectors)  // check everything before changing anything
            if (v.size() != dim_) throw std::invalid_argument("wrong dimension");
        std::unordered_set<uint64_t> fresh;
        for (uint64_t id : ids)
            if (seen_.count(id) || !fresh.insert(id).second) throw std::invalid_argument("duplicate id");
        if (centres_.empty()) train(vectors);  // first batch also builds the clusters
        for (size_t i = 0; i < ids.size(); i++) add(ids[i], vectors[i]);
    }
    std::vector<std::pair<float, uint64_t>> search(const std::vector<float>& q,
                                                   size_t k, size_t nprobe) const;
    // delete a vector; returns false if the id is not there
    bool remove(uint64_t id);
    // replace the vector stored under an existing id
    void update(uint64_t id, const std::vector<float>& v) {
        if (v.size() != dim_) throw std::invalid_argument("wrong dimension");  // before removing
        if (!remove(id)) throw std::invalid_argument("unknown id");
        add(id, v);
    }
    size_t size() const;
    void save(const std::string& path) const;
    static IVF load(const std::string& path);
    size_t memoryBytes() const {  // centres, lists and (approximately) the id set
        size_t bytes = centres_.capacity() * sizeof(float);
        for (const auto& list : listData_) bytes += list.capacity() * sizeof(float);
        for (const auto& list : listIds_) bytes += list.capacity() * sizeof(uint64_t);
        bytes += seen_.bucket_count() * sizeof(void*) + seen_.size() * 3 * sizeof(void*);
        return bytes;
    }

private:
    size_t nearestCentre(const float* v) const;

    size_t dim_, nlist_;
    Metric metric_;
    std::vector<float> centres_;                  // nlist_ centres, back to back
    std::vector<std::vector<float>> listData_;    // vectors of each cluster
    std::vector<std::vector<uint64_t>> listIds_;  // their ids
    std::unordered_map<uint64_t, size_t> seen_;   // id -> cluster it is in
};
