#include "vector_store.hpp"
#include <algorithm>
#include <queue>
#include <stdexcept>
#include "distance.hpp"

VectorStore::VectorStore(size_t dim, Metric metric) : dim_(dim), metric_(metric) {}

size_t VectorStore::size() const { return ids_.size(); }

void VectorStore::add(uint64_t id, const std::vector<float>& v) {
    if (v.size() != dim_) throw std::invalid_argument("wrong dimension");
    if (!seen_.emplace(id, ids_.size()).second) throw std::invalid_argument("duplicate id");
    std::vector<float> x = v;
    if (metric_ == Metric::Cosine) normaliseVector(x);
    data_.insert(data_.end(), x.begin(), x.end());
    ids_.push_back(id);
}

// move the last vector into the gap, so the array stays without holes
bool VectorStore::remove(uint64_t id) {
    auto found = seen_.find(id);
    if (found == seen_.end()) return false;
    size_t gap = found->second, last = ids_.size() - 1;
    if (gap != last) {
        std::copy(data_.begin() + last * dim_, data_.end(), data_.begin() + gap * dim_);
        ids_[gap] = ids_[last];
        seen_[ids_[gap]] = gap;
    }
    data_.resize(last * dim_);
    ids_.pop_back();
    seen_.erase(id);
    return true;
}

std::vector<std::pair<float, uint64_t>> VectorStore::search(const std::vector<float>& q, size_t k) const {
    return searchFiltered(q, k, [](uint64_t) { return true; });
}

std::vector<std::pair<float, uint64_t>> VectorStore::searchFiltered(
    const std::vector<float>& q, size_t k, const std::function<bool(uint64_t)>& allow) const {
    if (q.size() != dim_) throw std::invalid_argument("wrong dimension");
    std::vector<float> x = q;
    if (metric_ == Metric::Cosine) normaliseVector(x);

    std::priority_queue<std::pair<float, uint64_t>> heap;  // farthest on top
    for (size_t i = 0; i < size(); i++) {
        if (!allow(ids_[i])) continue;  // skip before doing any maths
        const float* v = &data_[i * dim_];
        float d = metricDistance(metric_, x.data(), v, dim_);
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
