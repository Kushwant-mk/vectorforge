// helpers: raw binary read/write of plain values and vectors, used by save/load
#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>

template <class T>
void writeValue(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <class T>
void writeVector(std::ofstream& out, const std::vector<T>& v) {
    writeValue<uint64_t>(out, v.size());
    out.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}

template <class T>
T readValue(std::ifstream& in) {
    T value{};
    if (!in.read(reinterpret_cast<char*>(&value), sizeof(T)))
        throw std::runtime_error("index file is truncated");
    return value;
}

template <class T>
std::vector<T> readVector(std::ifstream& in) {
    std::vector<T> v(readValue<uint64_t>(in));
    if (!in.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T)))
        throw std::runtime_error("index file is truncated");
    return v;
}
