#include "vector_store.hpp"
#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>

// scale a vector to length 1 (used for cosine)
static void normalise(std::vector<float>& x) {
    float sum = 0;
    for (float val : x) sum += val * val;
    float len = std::sqrt(sum);
    if (len > 0)
        for (float& val : x) val /= len;
}

VectorStore::VectorStore(size_t dim, Metric metric) : dim_(dim), metric_(metric) {}

size_t VectorStore::size() const { return ids_.size(); }

void VectorStore::add(uint64_t id, const std::vector<float>& v) {
    if (v.size() != dim_) throw std::invalid_argument("wrong dimension");
    std::vector<float> x = v;
    if (metric_ == Metric::Cosine) normalise(x);
    data_.insert(data_.end(), x.begin(), x.end());
    ids_.push_back(id);
}

std::vector<std::pair<float, uint64_t>> VectorStore::search(const std::vector<float>& q, size_t k) const {
    if (q.size() != dim_) throw std::invalid_argument("wrong dimension");
    std::vector<float> x = q;
    if (metric_ == Metric::Cosine) normalise(x);

    std::priority_queue<std::pair<float, uint64_t>> heap;  // farthest on top
    for (size_t i = 0; i < size(); i++) {
        const float* v = &data_[i * dim_];
        float d = 0;
        for (size_t j = 0; j < dim_; j++) {
            if (metric_ == Metric::L2) d += (x[j] - v[j]) * (x[j] - v[j]);
            else d -= x[j] * v[j];
        }
        if (metric_ == Metric::Cosine) d += 1;
        heap.push({d, ids_[i]});
        if (heap.size() > k) heap.pop();   // drop the farthest
    }

    std::vector<std::pair<float, uint64_t>> out;
    while (!heap.empty()) {
        out.push_back(heap.top());
        heap.pop();
    }
    std::reverse(out.begin(), out.end());  // closest first
    return out;
}