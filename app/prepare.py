"""Turn ML arXiv papers into vectors that the C++ search program can read."""
import struct
from pathlib import Path

from datasets import load_dataset
from sentence_transformers import SentenceTransformer

COUNT = 20000
OUT = Path("data/papers")


def clean(text):
    """One line, no tabs."""
    return " ".join(text.split())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    papers = load_dataset("CShorten/ML-ArXiv-Papers", split="train").select(range(COUNT))
    titles = [clean(p["title"]) for p in papers]
    abstracts = [clean(p["abstract"]) for p in papers]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [f"{t}. {a}" for t, a in zip(titles, abstracts)]
    vectors = model.encode(texts, batch_size=64, show_progress_bar=True)

    # fvecs format (same as SIFT): int32 dimension, then that many float32
    with open(OUT / "vectors.fvecs", "wb") as f:
        for v in vectors:
            f.write(struct.pack("<i", len(v)))
            f.write(v.astype("<f4").tobytes())

    # line i describes vector i
    with open(OUT / "papers.tsv", "w", encoding="utf-8") as f:
        for t, a in zip(titles, abstracts):
            f.write(f"{t}\t{a}\n")

    print(f"Saved {len(vectors)} papers, dimension {len(vectors[0])}, in {OUT}")


if __name__ == "__main__":
    main()