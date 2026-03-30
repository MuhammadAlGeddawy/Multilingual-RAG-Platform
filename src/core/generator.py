import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class LLMGenerator:
    def __init__(self, model_id="qwen/qwen3-8b"):
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )
        self.model = model_id

    def generate_answer(self, query: str, contexts: list):
        # 1. Format Context safely from the NEW enriched results
        formatted_contexts = []
        for c in contexts:
            # Check if it's the result dict from your FAISSRetriever
            if isinstance(c, dict) and 'content' in c:
                # In your reindex script, you saved the text inside the metadata dict
                # accessible via c['content']['text']
                text = c['content'].get('text', "")
                formatted_contexts.append(text)
            elif isinstance(c, str):
                formatted_contexts.append(c)
        
        context_text = "\n---\n".join(formatted_contexts)
        
        # 2. Construct the RAG Prompt
        messages = [
            {
                "role": "system", 
                "content": (
                    "You are a professional assistant. Use the provided context to answer the question. "
                    "If the answer isn't in the context, say 'I do not have enough information based on the documents.' "
                    "Keep your answer concise and factual."
                )
            },
            {
                "role": "user", 
                "content": f"Context:\n{context_text}\n\nQuestion: {query}"
            }
        ]

        try:
            # 3. API Call
            response = self.client.chat.completions.create(
                extra_headers={
                    "HTTP-Referer": "http://localhost:8000",
                    "X-Title": "Multilingual RAG Platform",
                },
                model=self.model,
                messages=messages,
                temperature=0.1, 
                max_tokens=500
            )
            
            answer = response.choices[0].message.content
            return self._validate_response(answer)
            
        except Exception as e:
            return f"Error connecting to OpenRouter: {str(e)}"

    def _validate_response(self, answer: str):
        if not answer or len(answer.strip()) < 5:
            return "I'm sorry, I couldn't generate a valid response."
        return answer.strip()