from sentence_transformers import SentenceTransformer
import torch

class MultilingualEmbedder:
    def __init__(self, model_name='paraphrase-multilingual-MiniLM-L12-v2'):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = SentenceTransformer(model_name, device=self.device)

    def encode(self, texts):
        """Converts list of strings into a list of embeddings."""
        return self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)