// Queries per second of HNSW with 1, 2, 4, ... threads
#include <iostream>
#include <thread>
#include "common.hpp"
#include "hnsw.hpp"

int main(int argc, char** argv) {
    const size_t N = argc > 1 ? std::stoul(argv[1]) : 100000;
    auto base = readVecs("data/sift/sift_base.fvecs", N);
    auto queries = readVecs("data/sift/sift_query.fvecs", 10000);
    std::vector<uint64_t> ids(base.size());
    for (size_t i = 0; i < ids.size(); i++) ids[i] = i;

    HNSW index(128, Metric::L2);
    index.addBatch(ids, base);

    std::ofstream csv("results/threads.csv");
    if (!csv) throw std::runtime_error("create the results folder first");
    csv << "n,threads,queries_per_s,speedup\n";
    double one = 0;
    for (size_t t = 1; t <= std::thread::hardware_concurrency(); t *= 2) {
        auto start = Clock::now();
        index.searchBatch(queries, 10, 50, t);
        double qps = queries.size() / seconds(start);
        if (t == 1) one = qps;
        csv << base.size() << ',' << t << ',' << qps << ',' << qps / one << '\n';
        std::cout << t << " threads: " << qps << " queries/s (" << qps / one << "x)\n";
    }
}
