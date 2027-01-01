# VectorForge

A vector search engine written from scratch in C++17, built for ACM IIT Roorkee Winter Open Projects 2026-27.

## Features
- Cosine similarity, Euclidean distance and dot product
- Exact (brute-force) Top-K search
- HNSW with the diverse neighbour-selection heuristic, plus save/load
- IVF with its own k-means, plus save/load
- Bulk insertion; duplicate ids and wrong dimensions are rejected
- Metadata filtering (brute force and HNSW)
- Delete and update of vectors in all three indexes
- Parallel HNSW queries and graph compaction
- Demo: search 20,000 machine learning papers by meaning

Architecture, design decisions, complexity and limitations are in [DESIGN.md](DESIGN.md).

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

## Tests
```bash
./build/test_basic       # metrics, top-K edge cases, bad input
./build/test_bulk        # bulk insert matches one-by-one insert
./build/test_save_load   # saved index gives the same results
./build/test_distance    # AVX2 distances match a simple loop
./build/test_delete      # delete and update
./build/test_parallel    # threads, rare filter, compact
ctest --test-dir build   # run all tests
```

## Benchmarks
```bash
python3 -m venv .venv && source .venv/bin/activate   # needs python3-venv
pip install matplotlib
for n in 1000 10000 100000 1000000; do ./build/bench_all $n; done
python3 bench/plot.py
./build/bench_params 100000 && python3 bench/plot_params.py   # M, efConstruction, nlist
./build/bench_threads 100000   # queries per second by thread count
```

## Demo: research paper search
Uses the pretrained model `all-MiniLM-L6-v2` for embeddings (384 dimensions). The search itself is our HNSW index. Run from the repository root, in the same environment.
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers datasets
python3 app/prepare.py   # download and embed 20,000 papers (once)
python3 app/search.py    # type a question, or: question | word  (title filter)
```
The first search run builds the index and saves it in `data/papers/`.

## Usage
```cpp
HNSW index(128, Metric::L2);
index.add(id, vec);
auto results = index.search(query, 10, 50);  // (distance, id) pairs
index.save("index.bin");
auto loaded = HNSW::load("index.bin");
```

## Results (SIFT, 100,000 vectors, 1,000 queries, recall@10)
Measured single-threaded on 13th Gen Intel(R) Core(TM) i5-1334U, 15Gi RAM available to WSL.

| Method | Recall@10 | Latency (ms) | Speedup | Build (s) | Memory (MB) |
|---|---|---|---|---|---|
| Brute force | 1.000 | 9.75 | 1x | 0.2 | 69 |
| HNSW (efSearch=50) | 0.979 | 0.37 | 26x | 77 | 85 |
| HNSW (efSearch=100) | 0.996 | 0.52 | 19x | 77 | 85 |
| IVF (nprobe=20) | 0.975 | 1.04 | 9x | 1.8 | 76 |
| IVF (nprobe=50) | 0.998 | 1.94 | 5x | 1.8 | 76 |

All methods use AVX2 distance functions, including brute force. Latencies vary by up to about 1.5 times between runs; recall does not.

At 1,000,000 vectors, HNSW (`efSearch=50`) takes 0.47 ms at recall 0.941, 221x faster than brute force (104.2 ms). Details are in [DESIGN.md](DESIGN.md).

![Recall vs latency](results/recall_latency_100000.png)

## Demo video
To be added.

## AI use
I used an AI assistant (Claude) for setup help, explanations, debugging and review. It also wrote much of the code, including the search algorithms, save/load and benchmarks.
