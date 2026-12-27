// helpers shared by benchmark programs
#pragma once
#include <chrono>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

// reads up to limit rows of an .fvecs file
inline std::vector<std::vector<float>> readVecs(const std::string& path, size_t limit) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<float>> rows;
    int32_t dim = 0;
    while (rows.size() < limit && in.read(reinterpret_cast<char*>(&dim), 4)) {
        std::vector<float> row(dim);
        if (!in.read(reinterpret_cast<char*>(row.data()), dim * 4))
            throw std::runtime_error(path + " is truncated");
        rows.push_back(row);
    }
    return rows;
}

inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
