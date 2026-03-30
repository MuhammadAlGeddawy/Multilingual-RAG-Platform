import numpy as np
import os
from src.processing.preprocessor import NQPreprocessor
from src.core.retriever import FAISSRetriever
from sentence_transformers import SentenceTransformer

def run_reindexing():
    # 1. Initialize components
    # Using the same settings as your preprocessor.py
    preprocessor = NQPreprocessor(chunk_size=400, overlap=50)
    
    print("🔧 Loading Embedder (MiniLM)...")
    embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    retriever = FAISSRetriever()
    
    # 2. Process and Enrich Dataset
    input_csv = os.path.join("data", "raw", "Natural-Questions-Filtered.csv")
    
    if not os.path.exists(input_csv):
        print(f"❌ ERROR: Source file not found at {input_csv}")
        return

    print(f"Step 1: Processing and Enriching Dataset from {input_csv}...")
    processed_chunks = preprocessor.process_dataset(input_csv)
    
    if not processed_chunks:
        print("❌ ERROR: No chunks were processed. Check your CSV column names.")
        return

    # Extracting text for embedding and metadata for storage
    # NOTE: With your updated preprocessor, 'text' is now inside 'metadata' too!
    texts = [item['text'] for item in processed_chunks]
    metadatas = [item['metadata'] for item in processed_chunks]
    
    # 3. Generate New Embeddings
    print(f"Step 2: Vectorizing {len(texts)} chunks. This may take a minute...")
    embeddings = embedder.encode(texts, show_progress_bar=True)
    
    # 4. Save to FAISS
    print("Step 3: Saving to FAISS index...")
    # Convert to float32 (FAISS requirement) and add to index
    retriever.add_to_index(np.array(embeddings).astype('float32'), metadatas)
    
    output_path = "data/processed/nq_index.bin"
    
    # Ensure the directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    retriever.save_index(output_path)
    
    print(f"✅ Success! Vectorized {len(texts)} chunks.")
    print(f"📦 Files saved: {output_path} and {output_path}.meta")

if __name__ == "__main__":
    run_reindexing()