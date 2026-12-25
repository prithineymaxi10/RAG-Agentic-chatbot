# retriever.py
import faiss
import numpy as np
import json
import os

def build_index(embeddings, chunks, folder_path):
    """
    Builds a FAISS index and saves it along with chunks in the specified folder.
    """
    index_path = os.path.join(folder_path, "faiss_index.bin")
    chunks_path = os.path.join(folder_path, "docs_chunks.json")
    
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine-like if vectors normalized
    
    # normalize for cosine
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    
    faiss.write_index(index, index_path)
    
    # also save chunks
    os.makedirs(os.path.dirname(chunks_path), exist_ok=True)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    
    return index

def load_index(folder_path):
    """
    Loads the FAISS index and chunks from the specified folder.
    """
    index_path = os.path.join(folder_path, "faiss_index.bin")
    chunks_path = os.path.join(folder_path, "docs_chunks.json")
    
    if not os.path.exists(index_path) or not os.path.exists(chunks_path):
        return None
        
    index = faiss.read_index(index_path)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    return index, chunks

def search(index, query_vector, top_k=3):
    # expects normalized
    faiss.normalize_L2(query_vector)
    D, I = index.search(query_vector, top_k)
    return I[0], D[0]