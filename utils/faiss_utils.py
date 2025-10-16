import faiss
import numpy as np
import os

def normalize_vectors(vectors):
    """
    Normalize vectors so that cosine similarity = inner product
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-10, None)

def build_faiss_index(vectors, index_path='../artifacts/faiss_index.index'):
    """
    Build and save a FAISS index for efficient similarity search.
    """
    print("🔹 Normalizing vectors for cosine similarity...")
    normalized_vectors = normalize_vectors(vectors).astype('float32')

    dim = normalized_vectors.shape[1]
    print(f"🔹 Building FAISS IndexFlatIP of dimension {dim}...")

    index = faiss.IndexFlatIP(dim)
    index.add(normalized_vectors)
    print(f"✅ Added {index.ntotal} vectors to FAISS index.")

    # Save the index
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    print(f"💾 FAISS index saved at: {index_path}")

    return index

def load_faiss_index(index_path='../artifacts/faiss_index.index'):
    """
    Load FAISS index from file
    """
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"FAISS index not found at {index_path}")
    index = faiss.read_index(index_path)
    print(f"📂 Loaded FAISS index from: {index_path}")
    return index

def search_similar_news(query_vector, index, top_k=3):
    """
    Search top-k similar news for a given query vector
    """
    query_vector = query_vector.reshape(1, -1).astype('float32')
    faiss.normalize_L2(query_vector)  # normalize for cosine similarity

    distances, indices = index.search(query_vector, top_k)
    return indices[0], distances[0]
