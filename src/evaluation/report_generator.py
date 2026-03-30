import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os

class PerformanceReporter:
    def __init__(self, output_dir="data/reports"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_summary_report(self, results_df):
        if results_df is None or results_df.empty:
            print("⚠️ Cannot generate report: DataFrame is empty.")
            return None

        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle("📊 RAG System Performance Analysis", fontsize=16)

        sns.histplot(results_df['latency_ms'], kde=True, ax=axes[0, 0], color="skyblue")
        axes[0, 0].set_title("Latency Distribution (ms)")

        sns.barplot(x=["Hit Rate@K", "MRR"], 
                    y=[results_df['hit_rate'].mean(), results_df['mrr'].mean()], 
                    ax=axes[0, 1], palette="viridis")
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].set_title("Retrieval Accuracy Metrics")

        avg_values = [results_df['rougeL'].mean(), results_df['bleu'].mean()]
        axes[1, 0].pie(avg_values, labels=['rougeL', 'bleu'], autopct='%1.1f%%', colors=['#ff9999','#66b3ff'])
        axes[1, 0].set_title("Quality Score Comparison")

        sns.scatterplot(data=results_df, x="latency_ms", y="rougeL", ax=axes[1, 1], hue="hit_rate")
        axes[1, 1].set_title("Latency vs. Answer Quality")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        report_path = os.path.join(self.output_dir, "performance_viz.png")
        plt.savefig(report_path)
        results_df.describe().to_csv(os.path.join(self.output_dir, "metrics_summary.csv"))
        print(f"✅ Report visualization saved to: {report_path}")
        return report_path