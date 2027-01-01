#include "hnsw.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <thread>
#include "binary_io.hpp"
#include "distance.hpp"

HNSW::HNSW(size_t dim, Metric metric, size_t M, size_t efConstruction)
    : dim_(dim), M_(M), efConstruction_(efConstruction), metric_(metric) {
    if (dim == 0) throw std::invalid_argument("dim must be positive");
    if (M < 2) throw std::invalid_argument("M must be at least 2");
}

size_t HNSW::size() const { return seen_.size(); }  // live vectors only

// the node stays in the graph, so paths through it keep working
bool HNSW::remove(uint64_t id) {
    auto found = seen_.find(id);
    if (found == seen_.end()) return false;
    deleted_[found->second] = 1;
    seen_.erase(found);
    return true;
}

float HNSW::distance(const float* a, const float* b) const {
    return metricDistance(metric_, a, b, dim_);
}

int HNSW::randomLevel() {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u = 1.0 - uni(rng_);  // in (0, 1], so log is safe
    return static_cast<int>(-std::log(u) / std::log(static_cast<double>(M_)));
}

std::vector<HNSW::Pair> HNSW::searchLayer(const float* q, int entry,
                                          size_t ef, int layer) const {
    auto dist = [&](int i) { return distance(q, &data_[i * dim_]); };
    // node i was visited in this search if visited[i] == stamp. Each thread has
    // its own copy, so searches can run at the same time
    static thread_local std::vector<uint32_t> visited;
    static thread_local uint32_t stamp = 0;
    if (visited.size() < ids_.size()) visited.resize(ids_.size(), 0);
    if (++stamp == 0) {  // counter wrapped around: reset the marks
        std::fill(visited.begin(), visited.end(), 0);
        stamp = 1;
    }
    visited[entry] = stamp;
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
            if (visited[nb] == stamp) continue;  // already seen
            visited[nb] = stamp;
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
    if (seen_.count(id)) throw std::invalid_argument("duplicate id");
    std::vector<float> x = v;
    if (metric_ == Metric::Cosine) normaliseVector(x);

    int node = static_cast<int>(ids_.size());
    int level = randomLevel();
    seen_[id] = node;
    deleted_.push_back(0);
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
    if (metric_ == Metric::Cosine) normaliseVector(x);
    if (entry_ < 0) return {};  // empty index

    // greedy walk down to layer 1
    int cur = entry_;
    for (int layer = maxLevel_; layer > 0; layer--) {
        cur = searchLayer(x.data(), cur, 1, layer)[0].second;
    }

    // wider search on the bottom layer, leaving out deleted nodes; if that
    // leaves fewer than k results, search again with twice as many candidates
    size_t wanted = std::min(k, size());
    for (size_t ef = std::max({efSearch, k, size_t(1)});; ef *= 2) {
        std::vector<std::pair<float, uint64_t>> out;
        for (const auto& [d, node] : searchLayer(x.data(), cur, ef, 0))
            if (out.size() < wanted && !deleted_[node]) out.push_back({d, ids_[node]});
        if (out.size() == wanted || ef >= ids_.size()) return out;
    }
}

std::vector<std::pair<float, uint64_t>> HNSW::searchFiltered(
    const std::vector<float>& q, size_t k, size_t efSearch,
    const std::function<bool(uint64_t)>& allow) const {
    size_t ef = std::max({efSearch, k, size_t(1)});
    std::vector<std::pair<float, uint64_t>> kept;
    for (const auto& r : search(q, ef, ef))
        if (kept.size() < k && allow(r.second)) kept.push_back(r);
    if (kept.size() == k) return kept;

    // too few matches among the candidates: check every allowed vector instead
    std::vector<float> x = q;
    if (metric_ == Metric::Cosine) normaliseVector(x);
    std::priority_queue<std::pair<float, uint64_t>> heap;  // farthest on top
    for (size_t node = 0; node < ids_.size(); node++) {
        if (deleted_[node] || !allow(ids_[node])) continue;
        heap.push({distance(x.data(), &data_[node * dim_]), ids_[node]});
        if (heap.size() > k) heap.pop();
    }
    kept.clear();
    while (!heap.empty()) {
        kept.push_back(heap.top());
        heap.pop();
    }
    std::reverse(kept.begin(), kept.end());  // closest first
    return kept;
}

std::vector<std::vector<std::pair<float, uint64_t>>> HNSW::searchBatch(
    const std::vector<std::vector<float>>& queries, size_t k, size_t efSearch,
    size_t threads) const {
    for (const auto& q : queries)  // check first: a thread must not throw
        if (q.size() != dim_) throw std::invalid_argument("wrong dimension");
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());

    std::vector<std::vector<std::pair<float, uint64_t>>> results(queries.size());
    std::vector<std::thread> workers;
    for (size_t t = 0; t < threads; t++) {
        // thread t takes queries t, t + threads, t + 2 * threads, ...
        workers.emplace_back([&, t] {
            for (size_t i = t; i < queries.size(); i += threads)
                results[i] = search(queries[i], k, efSearch);
        });
    }
    for (auto& w : workers) w.join();
    return results;
}

void HNSW::compact() {
    HNSW fresh(dim_, metric_, M_, efConstruction_);
    for (size_t node = 0; node < ids_.size(); node++) {
        if (deleted_[node]) continue;
        const float* v = &data_[node * dim_];
        fresh.add(ids_[node], std::vector<float>(v, v + dim_));
    }
    *this = std::move(fresh);
}

static const uint32_t kMagic = 0x32534E48;     // "HNS2": identifies our files
static const uint32_t kOldMagic = 0x57534E48;  // files saved before deletion existed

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
    writeVector(out, deleted_);
    out.flush();
    if (!out) throw std::runtime_error("failed while writing " + path);
}

HNSW HNSW::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    uint32_t magic = readValue<uint32_t>(in);
    if (magic != kMagic && magic != kOldMagic)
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
    index.deleted_ = magic == kMagic ? readVector<char>(in)
                                     : std::vector<char>(index.ids_.size(), 0);
    for (size_t node = 0; node < index.ids_.size(); node++)
        if (!index.deleted_[node]) index.seen_[index.ids_[node]] = static_cast<int>(node);
    return index;
}
