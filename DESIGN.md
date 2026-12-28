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

**Save/load:** IVF files store the parameters, cluster centres and every list. The id set is rebuilt on load.

### Metadata filtering
`searchFiltered` takes a function that says which ids are allowed. Brute force skips the others before computing distances. HNSW searches, drops the others, and repeats with a 4 times larger candidate list until k remain or everything was examined.

### Delete and update
`remove(id)` and `update(id, vector)` work on all three indexes. Brute force and IVF move the last vector of the array or list into the gap. HNSW only marks the node as deleted: its links are still used to travel through the graph, but it is never returned. An update is a remove followed by an add.

## Design decisions

| Decision | Reason |
|---|---|
| C++17 | control over memory layout and speed |
| One flat array for vectors | contiguous memory, fewer cache misses |
| HNSW and IVF both | graph and clustering approaches can be compared |
| AVX2 + FMA distance functions | 16 floats per loop step; plain C++ is used without AVX2 |
| Visit stamps in HNSW | avoids building a hash set on every layer search |
| Fixed random seeds | same results on every run |
| Defaults M=16, efConstruction=200 | common values; checked in the parameter experiments below |
| `nlist = sqrt(N)` in benchmarks | balances query time and k-means time (see experiments) |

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

- At 100,000 vectors HNSW (`efSearch=50`) reaches recall 0.979 at 0.37 ms; IVF (`nprobe=20`) reaches 0.975 at 1.04 ms; brute force takes 9.75 ms.
- Near-exact recall costs more: HNSW reaches 0.996 at 0.52 ms, IVF 0.998 at 1.94 ms.
- HNSW pays for this with a longer build: 77 s against 1.8 s for IVF, and 85 MB against 76 MB.
- At 1,000 vectors an approximate index matters little: HNSW with `efSearch=200` is slower than brute force.
- Raising `efSearch` or `nprobe` buys recall with latency.

Latencies are from one machine and move between runs. Full numbers are in `results/`.

## Parameter experiments
SIFT, 100,000 vectors, 1,000 queries. Run `./build/bench_params 100000` to repeat.

**HNSW `M`** (`efConstruction=200`, `efSearch=50`)

| M | Recall@10 | Latency (ms) | Build (s) | Memory (MB) |
|---|---|---|---|---|
| 8 | 0.943 | 0.24 | 67 | 66 |
| 16 | 0.979 | 0.33 | 83 | 70 |
| 32 | 0.989 | 0.35 | 85 | 73 |

More links give higher recall at the same `efSearch`, but cost build time and memory. M=16 gains a lot of recall over M=8, while M=32 adds only 0.01 more, so M=16 is a good middle choice.

![M](results/param_M.png)

**HNSW `efConstruction`** (`M=16`, `efSearch=50`)

| efConstruction | Recall@10 | Build (s) |
|---|---|---|
| 50 | 0.961 | 19 |
| 100 | 0.973 | 37 |
| 200 | 0.979 | 83 |
| 400 | 0.982 | 145 |

Returns shrink quickly: going from 200 to 400 adds 75% more build time for 0.003 more recall. 100 is a good choice when build time matters.

![efConstruction](results/param_efConstruction.png)

**IVF `nlist`** (settings that reach about 0.975 recall or more)

| nlist | nprobe | Recall@10 | Latency (ms) | Build (s) |
|---|---|---|---|---|
| 100 | 10 | 0.976 | 1.11 | 0.4 |
| 316 | 20 | 0.975 | 0.70 | 1.7 |
| 1000 | 50 | 0.983 | 0.70 | 12 |

With few clusters each list is long, so queries are slower. 1000 clusters queried about as fast as 316 but took 7 times longer to build. `nlist=316`, about `sqrt(N)`, is the best balance of these three.

![nlist](results/param_nlist.png)

The same settings can differ in latency between the two benchmark programs; timings move between runs. Memory here is lower than in the main benchmark because bulk insert reserves space once, while one-by-one insert leaves spare capacity.

## Limitations
- Single-threaded. HNSW `search` is not thread-safe because the visit stamps are shared.
- Deleted HNSW nodes stay in the graph, so memory is not freed and searches slow down after many deletions. Rebuild the index to reclaim it.
- IVF builds its clusters with L2 even when the metric is cosine or dot.
- No quantization.
- Filtering searches wider until it has k matches, so a rare filter makes HNSW much slower than brute force.
- Not yet measured at 1 million vectors.
