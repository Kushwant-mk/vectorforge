"""Ask a question, get the closest research papers from our C++ index."""
import subprocess
import sys

from sentence_transformers import SentenceTransformer


def main():
    with open("data/papers/papers.tsv", encoding="utf-8") as f:
        papers = [line.rstrip("\n").split("\t", 1) for line in f]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    server = subprocess.Popen(["./build/search_server"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    if not server.stdout.readline().startswith("READY"):
        sys.exit("search server did not start")

    while True:
        try:
            line = input("\nSearch (add '| word' to filter titles, empty to quit): ")
        except (EOFError, KeyboardInterrupt):
            break
        query, _, word = line.partition("|")
        query = query.strip()
        word = (word.split() or ["-"])[0]  # one word; "-" means no filter
        if not query:
            break

        vector = model.encode(query)
        server.stdin.write(word + " " + " ".join(str(float(x)) for x in vector) + "\n")
        server.stdin.flush()

        count, same, hnsw_ms, exact_ms = server.stdout.readline().split()
        if count == "0":
            print("No paper title contains that word.")
        for rank in range(1, int(count) + 1):
            paper_id, score = server.stdout.readline().split()
            title, abstract = papers[int(paper_id)]
            print(f"\n{rank}. {title}  (similarity {float(score):.2f})")
            print(f"   {abstract[:200]}...")

        print(f"\nHNSW {float(hnsw_ms):.2f} ms | brute force {float(exact_ms):.2f} ms | "
              f"{same}/{count} match the exact results")

    server.stdin.close()
    server.wait()


if __name__ == "__main__":
    main()
