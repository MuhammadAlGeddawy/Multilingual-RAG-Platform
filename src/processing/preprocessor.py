import pandas as pd
import uuid

class NQPreprocessor:
    def __init__(self, chunk_size=400, overlap=50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def create_chunks(self, text):
        if not isinstance(text, str): return []
        words = text.split()
        chunks = []
        for i in range(0, len(words), self.chunk_size - self.overlap):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
        return chunks

    def enrich_metadata(self, question, wiki_title, answer_text):
        """Phase 1 Requirement: Metadata enrichment (types, domains, difficulty)"""
        q_lower = str(question).lower()
        if any(w in q_lower for w in ["who", "played", "actor", "actress"]):
            q_type = "Person/Entity"
        elif any(w in q_lower for w in ["when", "year", "date"]):
            q_type = "Temporal/Date"
        elif "where" in q_lower:
            q_type = "Location"
        else:
            q_type = "Description/Fact"

        entertainment_keywords = ["film", "movie", "actor", "series", "music", "band", "tv", "star", "mother"]
        science_keywords = ["physics", "biology", "planet", "chemical", "space", "science"]
        
        domain = "General"
        title_lower = str(wiki_title).lower()
        if any(k in title_lower for k in entertainment_keywords):
            domain = "Entertainment"
        elif any(k in title_lower for k in science_keywords):
            domain = "Science"
        elif any(k in title_lower for k in ["history", "war", "treaty", "confederation"]):
            domain = "History"

        words_count = len(str(answer_text).split())
        difficulty = "Intermediate"
        if words_count < 30:
            difficulty = "Easy"
        elif words_count > 150:
            difficulty = "Hard"

        return domain, q_type, difficulty

    def process_dataset(self, file_path):
        df = pd.read_csv(file_path)
        processed_data = []

        for _, row in df.iterrows():
            question = row['question']
            long_ans = row['long_answers']
            short_ans = row['short_answers']
            wiki_title = row.get('title', 'Unknown Topic') 
            
            chunks = self.create_chunks(long_ans)
            domain, q_type, difficulty = self.enrich_metadata(question, wiki_title, long_ans)
            
            for chunk in chunks:
                # REINDEX SCRIPT ADAPTER:
                # item['text'] is used for embedding
                # item['metadata'] is what gets saved to the .meta file
                processed_data.append({
                    "text": chunk, 
                    "metadata": {
                        "text": chunk,  # <-- CRITICAL: Include the text HERE so LLM sees it
                        "chunk_id": str(uuid.uuid4()),
                        "original_question": question,
                        "short_answer_gold": short_ans,
                        "domain": domain,
                        "question_type": q_type,
                        "difficulty": difficulty,
                        "is_multilingual": False 
                    }
                })
        return processed_data