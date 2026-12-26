#include "hnsw.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <queue>
#include <sstream>
#include <stdexcept>

HNSW::HNSW(size_t dim, Metric metric, size_t M, size_t efConstruction)
    : dim_(dim), M_(M), efConstruction_(efConstruction), metric_(metric) {}

size_t HNSW::size() const { return ids_.size(); }

static void normalise(std::vector<float>& x) {
    float sum = 0;
    for (float val : x) sum += val * val;
    float len = std::sqrt(sum);
    if (len > 0)
        for (float& val : x) val /= len;
}

float HNSW::distance(const float* a, const float* b) const {
    float d = 0;
    if (metric_ == Metric::L2) {
        for (size_t j = 0; j < dim_; j++) d += (a[j] - b[j]) * (a[j] - b[j]);
        return d;
    }
    for (size_t j = 0; j < dim_; j++) d -= a[j] * b[j];
    return metric_ == Metric::Cosine ? d + 1 : d;
}

int HNSW::randomLevel() {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u = 1.0 - uni(rng_);  // in (0, 1], so log is safe
    return static_cast<int>(-std::log(u) / std::log(static_cast<double>(M_)));
}

std::vector<HNSW::Pair> HNSW::searchLayer(const float* q, int entry,
                                          size_t ef, int layer) const {
    auto dist = [&](int i) { return distance(q, &data_[i * dim_]); };
    visited_.resize(ids_.size(), 0);
    if (++stamp_ == 0) {  // counter wrapped around: reset the marks
        std::fill(visited_.begin(), visited_.end(), 0);
        stamp_ = 1;
    }
    visited_[entry] = stamp_;
    std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> toVisit;
    std::priority_queue<Pair> best;
    float first = dist(entry);
    toVisit.push({first, entry});
    best.push({first, entry});

    while (!toVisit.empty()) {
        auto [d, node] = toVisit.top();
        toVisit.pop();
        if (d > best.top().first && best.size() >= ef) break;

        for (int nb : links_[node][layer]) {
            if (visited_[nb] == stamp_) continue;  // already seen
            visited_[nb] = stamp_;
            float nd = dist(nb);
            if (best.size() < ef || nd < best.top().first) {
                toVisit.push({nd, nb});
                best.push({nd, nb});
                if (best.size() > ef) best.pop();
            }
        }
    }

    std::vector<Pair> out;
    while (!best.empty()) { out.push_back(best.top()); best.pop(); }
    return {out.rbegin(), out.rend()};  // closest first
}

// Algorithm 4: take candidates closest first, and keep one only if it is closer
// to the base node than to every neighbour already kept (spreads out the links)
std::vector<int> HNSW::selectNeighbours(const std::vector<Pair>& candidates, size_t m) const {
    std::vector<int> kept;
    for (auto [d, c] : candidates) {
        if (kept.size() >= m) break;
        bool diverse = true;
        for (int other : kept) {
            if (distance(&data_[c * dim_], &data_[other * dim_]) < d) {
                diverse = false;
                break;
            }
        }
        if (diverse) kept.push_back(c);
    }
    return kept;
}

void HNSW::add(uint64_t id, const std::vector<float>& v) {
    if (v.size() != dim_) throw std::invalid_argument("wrong dimension");
    std::vector<float> x = v;
    if (metric_ == Metric::Cosine) normalise(x);

    int node = static_cast<int>(ids_.size());
    int level = randomLevel();
    data_.insert(data_.end(), x.begin(), x.end());
    ids_.push_back(id);
    links_.emplace_back(level + 1);  // one empty list per layer

    if (entry_ < 0) {  // first node
        entry_ = node;
        maxLevel_ = level;
        return;
    }

    // A: walk down the layers above the new node's level
    int cur = entry_;
    for (int layer = maxLevel_; layer > level; layer--) {
        cur = searchLayer(x.data(), cur, 1, layer)[0].second;
    }

    // B: connect the new node on each of its layers
    for (int layer = std::min(level, maxLevel_); layer >= 0; layer--) {
        std::vector<Pair> found = searchLayer(x.data(), cur, efConstruction_, layer);
        size_t maxLinks = (layer == 0) ? 2 * M_ : M_;

        for (int nb : selectNeighbours(found, M_)) {
            links_[node][layer].push_back(nb);
            links_[nb][layer].push_back(node);  // link both ways

            std::vector<int>& list = links_[nb][layer];
            if (list.size() > maxLinks) {  // too many: choose again from nb's point of view
                std::vector<Pair> sorted;
                for (int other : list)
                    sorted.push_back({distance(&data_[nb * dim_], &data_[other * dim_]), other});
                std::sort(sorted.begin(), sorted.end());
                list = selectNeighbours(sorted, maxLinks);
            }
        }
        cur = found[0].second;  // start point for the layer below
    }

    // C: a taller node becomes the new entry point
    if (level > maxLevel_) {
        entry_ = node;
        maxLevel_ = level;
    }
}

std::vector<std::pair<float, uint64_t>> HNSW::search(const std::vector<float>& q,
                                                     size_t k, size_t efSearch) const {
    if (q.size() != dim_) throw std::invalid_argument("wrong dimension");
    std::vector<float> x = q;
    if (metric_ == Metric::Cosine) normalise(x);
    if (entry_ < 0) return {};  // empty index

    // greedy walk down to layer 1
    int cur = entry_;
    for (int layer = maxLevel_; layer > 0; layer--) {
        cur = searchLayer(x.data(), cur, 1, layer)[0].second;
    }

    // wider search on the bottom layer
    size_t ef = std::max({efSearch, k, size_t(1)});
    std::vector<Pair> found = searchLayer(x.data(), cur, ef, 0);

    std::vector<std::pair<float, uint64_t>> out;
    for (size_t i = 0; i < std::min(k, found.size()); i++) {
        out.push_back({found[i].first, ids_[found[i].second]});
    }
    return out;
}

// helpers: raw binary read/write of plain values and vectors
template <class T>
static void writeValue(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <class T>
static void writeVector(std::ofstream& out, const std::vector<T>& v) {
    writeValue<uint64_t>(out, v.size());
    out.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}

template <class T>
static T readValue(std::ifstream& in) {
    T value{};
    if (!in.read(reinterpret_cast<char*>(&value), sizeof(T)))
        throw std::runtime_error("index file is truncated");
    return value;
}

template <class T>
static std::vector<T> readVector(std::ifstream& in) {
    std::vector<T> v(readValue<uint64_t>(in));
    if (!in.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T)))
        throw std::runtime_error("index file is truncated");
    return v;
}

static const uint32_t kMagic = 0x57534E48;  // "HNSW": identifies our files

void HNSW::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);

    writeValue(out, kMagic);
    writeValue<uint64_t>(out, dim_);
    writeValue<uint64_t>(out, M_);
    writeValue<uint64_t>(out, efConstruction_);
    writeValue<int32_t>(out, static_cast<int32_t>(metric_));
    writeValue<int32_t>(out, entry_);
    writeValue<int32_t>(out, maxLevel_);

    // random generator state, so inserts after loading behave the same
    std::ostringstream state;
    state << rng_;
    std::string s = state.str();
    writeVector(out, std::vector<char>(s.begin(), s.end()));

    writeVector(out, data_);
    writeVector(out, ids_);
    for (const auto& node : links_) {  // one node per id
        writeValue<uint64_t>(out, node.size());
        for (const auto& layer : node) writeVector(out, layer);
    }
    out.flush();
    if (!out) throw std::runtime_error("failed while writing " + path);
}

HNSW HNSW::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    if (readValue<uint32_t>(in) != kMagic)
        throw std::runtime_error(path + " is not an HNSW index");

    size_t dim = readValue<uint64_t>(in);
    size_t M = readValue<uint64_t>(in);
    size_t efConstruction = readValue<uint64_t>(in);
    Metric metric = static_cast<Metric>(readValue<int32_t>(in));

    HNSW index(dim, metric, M, efConstruction);
    index.entry_ = readValue<int32_t>(in);
    index.maxLevel_ = readValue<int32_t>(in);

    std::vector<char> state = readVector<char>(in);
    std::istringstream(std::string(state.begin(), state.end())) >> index.rng_;

    index.data_ = readVector<float>(in);
    index.ids_ = readVector<uint64_t>(in);
    index.links_.resize(index.ids_.size());
    for (auto& node : index.links_) {
        node.resize(readValue<uint64_t>(in));
        for (auto& layer : node) layer = readVector<int>(in);
    }
    return index;
}