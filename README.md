# VectorForge

A vector search engine written from scratch in C++17, built for ACM IIT Roorkee Winter Open Projects 2026-27.

## Features
- Cosine similarity, Euclidean distance and dot product
- Exact (brute-force) Top-K search
- HNSW with the diverse neighbour-selection heuristic, plus save/load
- IVF with its own k-means

## Build (Linux / WSL)
```bash
sudo apt install build-essential cmake
cmake -S . -B build && cmake --build build
```

## Dataset
```bash
mkdir -p data && cd data
wget ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
tar -xzf sift.tar.gz && cd ..
```

## Run
```bash
./build/test_save_load          # save/load test
./build/bench_all 100000        # brute force vs HNSW vs IVF
python3 bench/plot.py           # plots (needs matplotlib)
```

## Usage
```cpp
HNSW index(128, Metric::L2);
index.add(id, vec);
auto results = index.search(query, 10, 50);  // (distance, id) pairs
index.save("index.bin");
auto loaded = HNSW::load("index.bin");
```

## Results (SIFT, 100,000 vectors, 1,000 queries)
| Method | Recall@10 | Latency (ms) | Speedup |
|---|---|---|---|
| Brute force | 1.000 | 16.04 | 1x |
| HNSW (efSearch=50) | 0.979 | 0.39 | 41x |
| IVF (nprobe=20) | 0.975 | 1.30 | 12x |

![Recall vs latency](results/recall_latency_100000.png)

## Demo video
To be added.

## AI use
I used an AI assistant (Claude) for setup help, explanations, debugging and review. It also wrote much of the code, including the search algorithms, save/load and benchmarks.