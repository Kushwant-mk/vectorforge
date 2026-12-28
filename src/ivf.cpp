#include "ivf.hpp"
#include <algorithm>
#include <fstream>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include "binary_io.hpp"
#include "distance.hpp"

IVF::IVF(size_t dim, Metric metric, size_t nlist)
    : dim_(dim), nlist_(nlist), metric_(metric), listData_(nlist), listIds_(nlist) {
    if (dim == 0 || nlist == 0) throw std::invalid_argument("dim and nlist must be positive");
}

size_t IVF::size() const { return seen_.size(); }

size_t IVF::nearestCentre(const float* v) const {
    size_t best = 0;
    float bestDist = l2sq(v, &centres_[0], dim_);
    for (size_t c = 1; c < nlist_; c++) {
        float d = l2sq(v, &centres_[c * dim_], dim_);
        if (d < bestDist) {
            bestDist = d;
            best = c;
        }
    }
    return best;
}

void IVF::train(const std::vector<std::vector<float>>& vectors, size_t iterations) {
    if (vectors.size() < nlist_) throw std::invalid_argument("need at least nlist vectors");
    if (!seen_.empty()) throw std::logic_error("train before adding vectors");

    // k-means on a random sample (50 points per cluster is enough and much faster)
    std::mt19937 rng(42);
    std::vector<size_t> order(vectors.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    order.resize(std::min(vectors.size(), 50 * nlist_));

    std::vector<std::vector<float>> sample;
    for (size_t i : order) {
        if (vectors[i].size() != dim_) throw std::invalid_argument("wrong dimension");
        sample.push_back(vectors[i]);
        if (metric_ == Metric::Cosine) normaliseVector(sample.back());
    }

    // start from the first nlist random points
    centres_.clear();
    for (size_t c = 0; c < nlist_; c++)
        centres_.insert(centres_.end(), sample[c].begin(), sample[c].end());

    for (size_t it = 0; it < iterations; it++) {
        std::vector<float> sum(nlist_ * dim_, 0);
        std::vector<size_t> count(nlist_, 0);

        // step 1: give each point to its nearest centre
        for (const auto& v : sample) {
            size_t c = nearestCentre(v.data());
            count[c]++;
            for (size_t j = 0; j < dim_; j++) sum[c * dim_ + j] += v[j];
        }

        // step 2: move each centre to the average of its points
        std::uniform_int_distribution<size_t> pick(0, sample.size() - 1);
        for (size_t c = 0; c < nlist_; c++) {
            if (count[c] == 0) {  // empty cluster: restart it at a random point
                const auto& v = sample[pick(rng)];
                std::copy(v.begin(), v.end(), centres_.begin() + c * dim_);
                continue;
            }
            for (size_t j = 0; j < dim_; j++) centres_[c * dim_ + j] = sum[c * dim_ + j] / count[c];
        }
    }
}

void IVF::add(uint64_t id, const std::vector<float>& v) {
    if (centres_.empty()) throw std::logic_error("call train() first");
    if (v.size() != dim_) throw std::invalid_argument("wrong dimension");
    if (seen_.count(id)) throw std::invalid_argument("duplicate id");

    std::vector<float> x = v;
    if (metric_ == Metric::Cosine) normaliseVector(x);
    size_t c = nearestCentre(x.data());
    seen_[id] = c;
    listData_[c].insert(listData_[c].end(), x.begin(), x.end());
    listIds_[c].push_back(id);
}

// find the id in its list and move the last entry of that list into the gap
bool IVF::remove(uint64_t id) {
    auto found = seen_.find(id);
    if (found == seen_.end()) return false;
    std::vector<uint64_t>& ids = listIds_[found->second];
    std::vector<float>& data = listData_[found->second];
    size_t gap = std::find(ids.begin(), ids.end(), id) - ids.begin();
    size_t last = ids.size() - 1;
    if (gap != last) {
        std::copy(data.begin() + last * dim_, data.end(), data.begin() + gap * dim_);
        ids[gap] = ids[last];
    }
    data.resize(last * dim_);
    ids.pop_back();
    seen_.erase(found);
    return true;
}

std::vector<std::pair<float, uint64_t>> IVF::search(const std::vector<float>& q,
                                                    size_t k, size_t nprobe) const {
    if (q.size() != dim_) throw std::invalid_argument("wrong dimension");
    if (centres_.empty()) return {};
    std::vector<float> x = q;
    if (metric_ == Metric::Cosine) normaliseVector(x);

    // rank the clusters by how close their centre is to the query
    std::vector<std::pair<float, size_t>> ranked;
    for (size_t c = 0; c < nlist_; c++)
        ranked.push_back({metricDistance(metric_, x.data(), &centres_[c * dim_], dim_), c});
    nprobe = std::min(nprobe, nlist_);
    std::partial_sort(ranked.begin(), ranked.begin() + nprobe, ranked.end());

    // brute force inside the nprobe closest clusters
    std::priority_queue<std::pair<float, uint64_t>> heap;  // farthest on top
    for (size_t p = 0; p < nprobe; p++) {
        size_t c = ranked[p].second;
        for (size_t i = 0; i < listIds_[c].size(); i++) {
            float d = metricDistance(metric_, x.data(), &listData_[c][i * dim_], dim_);
            heap.push({d, listIds_[c][i]});
            if (heap.size() > k) heap.pop();
        }
    }

    std::vector<std::pair<float, uint64_t>> out;
    while (!heap.empty()) {
        out.push_back(heap.top());
        heap.pop();
    }
    std::reverse(out.begin(), out.end());  // closest first
    return out;
}

static const uint32_t kMagic = 0x31465649;  // "IVF1": identifies our files

void IVF::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);

    writeValue(out, kMagic);
    writeValue<uint64_t>(out, dim_);
    writeValue<uint64_t>(out, nlist_);
    writeValue<int32_t>(out, static_cast<int32_t>(metric_));
    writeVector(out, centres_);  // empty if not trained yet
    for (size_t c = 0; c < nlist_; c++) {
        writeVector(out, listData_[c]);
        writeVector(out, listIds_[c]);
    }
    out.flush();
    if (!out) throw std::runtime_error("failed while writing " + path);
}

IVF IVF::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    if (readValue<uint32_t>(in) != kMagic)
        throw std::runtime_error(path + " is not an IVF index");

    size_t dim = readValue<uint64_t>(in);
    size_t nlist = readValue<uint64_t>(in);
    Metric metric = static_cast<Metric>(readValue<int32_t>(in));

    IVF index(dim, metric, nlist);
    index.centres_ = readVector<float>(in);
    for (size_t c = 0; c < nlist; c++) {
        index.listData_[c] = readVector<float>(in);
        index.listIds_[c] = readVector<uint64_t>(in);
        for (uint64_t id : index.listIds_[c]) index.seen_[id] = c;
    }
    return index;
}
