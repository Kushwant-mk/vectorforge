#include <functional>
#include <iostream>
#include <queue>
#include <unordered_set>
#include <vector>

using Pair = std::pair<float, int>;  // (distance, node)

std::vector<Pair> searchLayer(const std::vector<float>& points,
                              const std::vector<std::vector<int>>& links,
                              float q, int entry, size_t ef) {
    auto dist = [&](int i) { return (points[i] - q) * (points[i] - q); };
    std::unordered_set<int> visited{entry};
    std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> toVisit;  // closest on top
    std::priority_queue<Pair> best;                                            // farthest on top
    toVisit.push({dist(entry), entry});
    best.push({dist(entry), entry});

    while (!toVisit.empty()) {
        auto [d, node] = toVisit.top();
        toVisit.pop();
        // nothing left can improve the results
        if (d > best.top().first && best.size() >= ef) break;

        for (int nb : links[node]) {
            if (!visited.insert(nb).second) continue;  // already seen
            float nd = dist(nb);
            if (best.size() < ef || nd < best.top().first) {
                toVisit.push({nd, nb});
                best.push({nd, nb});
                if (best.size() > ef) best.pop();  // drop the farthest
            }
        }
    }

    std::vector<Pair> out;
    while (!best.empty()) { out.push_back(best.top()); best.pop(); }
    return {out.rbegin(), out.rend()};  // closest first
}

int main() {
    // 10 points on a line, each linked to its left and right
    std::vector<float> points;
    std::vector<std::vector<int>> links(10);
    for (int i = 0; i < 10; i++) {
        points.push_back(i);
        if (i > 0) links[i].push_back(i - 1);
        if (i < 9) links[i].push_back(i + 1);
    }
    for (auto [d, node] : searchLayer(points, links, 6.2f, 0, 3))
        std::cout << node << " ";
    std::cout << "\n";
}