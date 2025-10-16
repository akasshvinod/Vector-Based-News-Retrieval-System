import numpy as np
import faiss
from gensim.models import FastText
import pandas as pd

# === Load trained FastText model ===
model = FastText.load("../models/fasttext_model.model")

# === Load FAISS index ===
index = faiss.read_index("../artifacts/faiss_index.index")

# === Load processed corpus ===
df = pd.read_csv("../artifacts/processed_corpus.csv")
corpus = df["text"].tolist()

# === Vectorize a query ===
def get_vector(text, model):
    """Convert text into average FastText vector."""
    words = [w for w in text.split() if w in model.wv.key_to_index]
    if not words:
        return np.zeros(model.vector_size)
    return np.mean([model.wv[w] for w in words], axis=0)

# === Search function ===
def search_similar_news(query, top_k=3):
    """Return top similar news from FAISS index."""
    query_vec = get_vector(query, model).reshape(1, -1).astype('float32')
    faiss.normalize_L2(query_vec)
    distances, indices = index.search(query_vec, top_k)

    print(f"\n🔎 Query: {query}\n")
    for i, (idx, dist) in enumerate(zip(indices[0], distances[0])):
        print(f"{i+1}. {df.iloc[idx]['headline']} (Score: {dist:.4f})")
        print(f"   → {df.iloc[idx]['short_description']}\n")

# === Example ===
query = "Stock market hits record high after tech rally"
search_similar_news(query)
