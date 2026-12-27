from sentence_transformers import SentenceTransformer
from chunk import make_chunks

model = SentenceTransformer("all-MiniLM-L6-v2")
chunks = make_chunks()
vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)

def search(question, k=3):
    q = model.encode(question, normalize_embeddings=True)
    scores = vectors @ q              # higher = closer in meaning
    return [(scores[i], chunks[i]) for i in scores.argsort()[::-1][:k]]

if __name__ == "__main__":
    for score, c in search(input("Question: ")):
        print(f"\n--- page {c['page']} | score {score:.2f} ---\n{c['text'][:400]}")