import numpy as np
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

class RAGEvaluator:
    def __init__(self):
        self.rouge = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        self.smoothing = SmoothingFunction().method1

    def calculate_retrieval_metrics(self, retrieved_results, gold_question, k=5):
        top_k = retrieved_results[:k]
        
        # Case-insensitive comparison against flattened API response
        hits = [
            1 if str(res.get('original_question', '')).lower().strip() == str(gold_question).lower().strip() 
            else 0 for res in top_k
        ]
        
        hit_rate = 1 if sum(hits) > 0 else 0
        precision_at_k = sum(hits) / k
        recall_at_k = 1 if sum(hits) > 0 else 0
        mrr = next((1 / (i + 1) for i, hit in enumerate(hits) if hit == 1), 0)

        return {
            "hit_rate": hit_rate,
            "precision_at_k": precision_at_k,
            "recall_at_k": recall_at_k,
            "mrr": mrr
        }

    def calculate_generation_metrics(self, generated_answer, gold_answer):
        if not generated_answer or not gold_answer:
            return {"rouge1": 0, "rougeL": 0, "bleu": 0}
        
        rouge_scores = self.rouge.score(str(gold_answer), str(generated_answer))
        bleu = sentence_bleu([str(gold_answer).split()], str(generated_answer).split(), smoothing_function=self.smoothing)
        
        return {
            "rouge1": rouge_scores['rouge1'].fmeasure,
            "rougeL": rouge_scores['rougeL'].fmeasure,
            "bleu": bleu
        }