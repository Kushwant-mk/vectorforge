# VectorForge design

## Architecture

```
app/prepare.py  -> vectors.fvecs, papers.tsv
app/search.py   -> embeds the question -> app/search_server.cpp
                                              |
        include/, src/:   VectorStore (exact) | HNSW | IVF
```

The three indexes are a C++17 library (`vf`). They share the `Metric` enum and offer `add`, `addBatch` and `search`. Search returns `(distance, id)` pairs, closest first; a smaller distance always means more similar.

| Metric | Distance used |
|---|---|
| Euclidean (L2) | squared L2 (same ranking, no square root) |
| Dot | negative dot product |
| Cosine | 1 - dot product of length-1 vectors |

For cosine, vectors are normalised once when added, so search does not recompute lengths.

## Algorithms

### Brute force (`VectorStore`)
Vectors are stored back to back in one array. A search compares the query with every vector and keeps the best k in a max-heap. It is exact, so it is the ground truth for recall.

### HNSW
A layered graph. Every node is on layer 0 and each higher layer holds fewer nodes. A node's top layer is `floor(-ln(u) / ln(M))` for uniform random u.

- **Search:** walk greedily from the entry point down to layer 1, then run a best-first search on layer 0 keeping `efSearch` candidates.
- **Insert:** walk down to the node's level, then on each layer find `efConstruction` candidates and link to at most M of them. A node may keep 2M links on layer 0 and M above.
- **Neighbour selection:** a candidate is kept only if it is closer to the new node than to any neighbour already kept. This spreads links across directions.
- **Save/load:** binary file with a magic number, parameters, vectors, ids, links and the random generator state.

### IVF
k-means splits the vectors into `nlist` clusters. It trains on a random sample of `50 * nlist` vectors for 10 iterations and restarts empty clusters at a random point. A search ranks the cluster centres and scans only the closest `nprobe` lists.

## Design decisions

| Decision | Reason |
|---|---|
| C++17 | control over memory layout and speed |
| One flat array for vectors | contiguous memory, fewer cache misses |
| HNSW and IVF both | graph and clustering approaches can be compared |
| Visit stamps in HNSW | avoids building a hash set on every layer search |
| Fixed random seeds | same results on every run |
| Defaults M=16, efConstruction=200 | common starting values; not yet swept |
| `nlist = sqrt(N)` in benchmarks | balances centre ranking against list scanning |

## Complexity

N vectors, d dimensions.

| | Build | Query | Memory |
|---|---|---|---|
| Brute force | O(Nd) | O(Nd + N log k) | O(Nd) |
| HNSW | about O(N log N) distance computations | about O(log N) in practice, not guaranteed | O(Nd + NM) |
| IVF | O(k-means) + O(N * nlist * d) | O(nlist * d + nprobe * (N / nlist) * d) | O(Nd + nlist * d) |

k-means costs O(iterations * 50 * nlist * nlist * d). The IVF query estimate assumes clusters of similar size.

## What the benchmarks show
SIFT, 128 dimensions, L2, 1,000 queries, recall@10.

- At 100,000 vectors HNSW reaches recall 0.979 at 0.39 ms; IVF reaches 0.975 at 1.30 ms; brute force takes 16.04 ms.
- HNSW pays for this with a longer build: 132 s against 11 s for IVF, and 81 MB against 75 MB.
- At 1,000 vectors an approximate index matters little: HNSW with `efSearch=200` is slower than brute force.
- Raising `efSearch` or `nprobe` buys recall with latency.

Full numbers are in `results/`.

## Limitations
- Single-threaded. HNSW `search` is not thread-safe because the visit stamps are shared.
- No deletion or updates.
- Only HNSW can be saved and loaded.
- `VectorStore` and HNSW do not yet reject duplicate ids.
- IVF builds its clusters with L2 even when the metric is cosine or dot.
- The brute-force loop checks the metric for every component, which may slow the baseline and so inflate speedups.
- No quantization or metadata filtering.
- Not yet measured at 1 million vectors.