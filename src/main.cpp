#include <iostream>
#include "vector_store.hpp"

int main() {
    VectorStore s(2, Metric::L2);
    s.add(1, {0, 0});
    s.add(2, {5, 5});
    s.add(3, {1, 1});
    for (auto [d, id] : s.search({0.9f, 0.9f}, 2))
        std::cout << id << " " << d << "\n";
}