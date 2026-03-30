import os
import json
from src.processing.preprocessor import NQPreprocessor
from src.core.embedder import MultilingualEmbedder
from src.core.retriever import FAISSRetriever

def main():
    # 1. Setup paths
    RAW_DATA_PATH = "data/raw/Natural-Questions-Base.csv" # Adjust filename as needed
    INDEX_PATH = "data/processed/faiss_index.bin"
    
    # 2. Initialize components
    preprocessor = NQPreprocessor(chunk_size=500, overlap=50)
    embedder = MultilingualEmbedder()
    retriever = FAISSRetriever(dimension=384) # 384 for MiniLM-L12

    print("--- Phase 1: Processing Dataset ---")
    processed_data = preprocessor.process_dataset(RAW_DATA_PATH)
    texts = [item['text'] for item in processed_data]
    
    print(f"Total chunks created: {len(texts)}")

    print("--- Phase 1: Generating Embeddings (Multilingual) ---")
    # This might take a few minutes depending on your CPU/GPU
    embeddings = embedder.encode(texts)

    print("--- Phase 1: Indexing in FAISS ---")
    retriever.add_to_index(embeddings, processed_data)
    
    # 3. Persist the index so we don't have to re-embed every time
    os.makedirs("data/processed", exist_ok=True)
    retriever.save_index(INDEX_PATH)
    print(f"Success! Index saved to {INDEX_PATH}")

if __name__ == "__main__":
    main()