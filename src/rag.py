
from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "documents"

# Local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def load_documents():
    chunks = []

    for file in DOCS_DIR.glob("*.txt"):
        text = file.read_text(encoding="utf-8")
        sections = text.split("\n## ")

        for section in sections:
            section = section.strip()
            if not section:
                continue

            lines = section.splitlines()
            heading = lines[0].replace("#", "").strip()
            content = "\n".join(lines[1:]).strip() if len(lines) > 1 else section

            if content:
                chunks.append({
                    "text": content,
                    "source": file.name,
                    "section": heading
                })

    return chunks


def build_index():
    chunks = load_documents()

    if not chunks:
        raise ValueError("No text documents found in documents folder.")

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True)
    return chunks, embeddings


def retrieve(query, chunks, embeddings, top_k=3):
    query_embedding = model.encode([query], convert_to_numpy=True)[0]

    # Cosine similarity
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    normalized_embeddings = embeddings / np.linalg.norm(
        embeddings, axis=1, keepdims=True
    )

    scores = normalized_embeddings @ query_embedding
    indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for i in indices:
        results.append({
            **chunks[i],
            "score": float(scores[i])
        })

    return results


if __name__ == "__main__":
    chunks, embeddings = build_index()

    query = "What software should a new employee install?"
    results = retrieve(query, chunks, embeddings)

    print("\n--- RAG TEST ---")
    for result in results:
        print(f"\nSource: {result['source']}")
        print(f"Section: {result['section']}")
        print(f"Score: {result['score']:.3f}")
        print(result["text"])
