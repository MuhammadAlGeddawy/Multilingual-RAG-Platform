import re
import faiss
import numpy as np
import pickle

class FAISSRetriever:
    def __init__(self, dimension=384): # 384 for MiniLM
        self.index = faiss.IndexFlatIP(dimension) # Inner Product for Cosine Similarity
        self.metadata_store = {}

    def add_to_index(self, embeddings, metadata_list):
        faiss.normalize_L2(embeddings)
        start_idx = self.index.ntotal
        self.index.add(embeddings)
        for i, meta in enumerate(metadata_list):
            self.metadata_store[start_idx + i] = meta

    def search(self, query_embedding, k=5):
        faiss.normalize_L2(query_embedding)
        distances, indices = self.index.search(query_embedding, k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx in self.metadata_store:
                results.append({
                    "score": float(dist),
                    "content": self.metadata_store[idx]
                })
        return results

    def save_index(self, path="data/processed/faiss_index.bin"):
        faiss.write_index(self.index, path)
        with open(path + ".meta", "wb") as f:
            pickle.dump(self.metadata_store, f)
    
    def load_index(self, path="data/processed/nq_index.bin"):
        self.index = faiss.read_index(path)
        with open(path + ".meta", "rb") as f:
            self.metadata_store = pickle.load(f)

class QueryProcessor:
    def __init__(self, embedder, generator=None):
        self.embedder = embedder
        self.generator = generator

    def normalize(self, query: str) -> str:
        query = query.lower().strip()
        query = re.sub(r'[^\w\s\?]', '', query)
        return query

    def expand_query_context(self, current_query: str, chat_history: list) -> str:
        """Uses the LLM to rewrite follow-up questions into standalone queries."""
        if not chat_history or not self.generator:
            return current_query
        
        history_text = ""
        for turn in chat_history[-2:]:
            history_text += f"{turn['role'].upper()}: {turn['content']}\n"
        if not any(word in current_query.lower() for word in ["she", "he", "they", "it", "that", "her", "his"]):
            return current_query

        # Otherwise, use a very strict prompt:
        rewrite_prompt = (
            "You are a query rewriter. Your ONLY job is to take a follow-up question and make it a standalone search query. "
            "If the question is already a standalone query, return it exactly as is.\n\n"
            f"History: {history_text}\n"
            f"Question: {current_query}\n"
            "Standalone Search Query:"
)
        try:
            # Generate the standalone query
            rewritten_query = self.generator.generate_answer(rewrite_prompt, contexts=[])
            # Clean response to get only the first line/sentence
            rewritten_query = rewritten_query.strip().split('\n')[0]
            print(f"🔄 DEBUG REWRITE: '{current_query}' -> '{rewritten_query}'")
            return rewritten_query
        except Exception as e:
            print(f"⚠️ Query Rewrite failed: {e}. Falling back to original.")
            return current_query