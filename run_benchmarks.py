import time
import asyncio
import httpx
import pandas as pd
import os
from src.evaluation.evaluator import RAGEvaluator
from src.evaluation.report_generator import PerformanceReporter

class RAGBenchmarkSuite:
    def __init__(self, api_url="http://127.0.0.1:8000/ask-question"):
        self.api_url = api_url
        self.evaluator = RAGEvaluator()
        self.reporter = PerformanceReporter()

    async def fetch_perf(self, client, question, gold_answer):
        start = time.perf_counter()
        try:
            response = await client.post(self.api_url, json={
                "question": str(question),
                "session_id": "benchmark_session"
            })
            
            if response.status_code != 200:
                print(f"❌ API Error {response.status_code}: {response.text}")
                return {"success": False}
                
            latency = (time.perf_counter() - start) * 1000
            data = response.json()
            
            retrieval_metrics = self.evaluator.calculate_retrieval_metrics(
                retrieved_results=data.get('sources', []),
                gold_question=question,
                k=5
            )
            
            gen_metrics = self.evaluator.calculate_generation_metrics(
                data.get('answer', ""), 
                gold_answer
            )
            
            return {**gen_metrics, **retrieval_metrics, "latency_ms": latency, "success": True}
        except Exception as e:
            print(f"⚠️ Benchmark Code Error: {e}")
            return {"success": False}

    async def run_benchmark(self, sample_size=10, concurrent_users=2):
        print(f"📊 Loading test data from CSV...")
        csv_path = "data/raw/Natural-Questions-Filtered.csv"
        df = pd.read_csv(csv_path).sample(sample_size)
        test_pairs = list(zip(df['question'], df['short_answers']))

        print(f"🔥 Running benchmark on {sample_size} samples...")
        start_time = time.perf_counter()
        
        limits = httpx.Limits(max_connections=concurrent_users)
        async with httpx.AsyncClient(timeout=60.0, limits=limits) as client:
            tasks = [self.fetch_perf(client, q, a) for q, a in test_pairs]
            raw_results = await asyncio.gather(*tasks)
            
        total_time = time.perf_counter() - start_time
        success_results = [r for r in raw_results if r.get('success')]
        
        if not success_results:
            print("❌ CRITICAL: 0 successful requests. Check if Uvicorn is running and API URL is correct!")
            return None

        results_df = pd.DataFrame(success_results)
        print(f"🚀 Throughput: {len(test_pairs) / total_time:.2f} RPS")
        self.reporter.generate_summary_report(results_df)
        return results_df

if __name__ == "__main__":
    suite = RAGBenchmarkSuite()
    try:
        asyncio.run(suite.run_benchmark(sample_size=10, concurrent_users=2))
        print("\n✅ Benchmark Complete.")
    except Exception as e:
        print(f"\n🛑 Benchmark failed: {e}")