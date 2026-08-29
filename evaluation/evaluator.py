import csv
import time
from pathlib import Path

from .metrics import precision_at_k, recall_at_k, hit_rate_at_k, reciprocal_rank


class Evaluator:
    def __init__(self, matcher, ground_truth_path):
        self.matcher = matcher
        self.ground_truth_path = Path(ground_truth_path)

    def evaluate(self, job_directory, output_path):
        rows = []
        with self.ground_truth_path.open(newline="", encoding="utf-8") as handle:
            ground_truth = list(csv.DictReader(handle))

        for row in ground_truth:
            jd_path = Path(job_directory) / row["job_file"]
            job_description = jd_path.read_text(encoding="utf-8")
            relevant = [item.strip() for item in row["relevant_resumes"].split(";") if item.strip()]

            start = time.perf_counter()
            result = self.matcher.match(job_description, k=10)
            latency_ms = (time.perf_counter() - start) * 1000

            predicted = [Path(item["resume_path"]).name for item in result["top_matches"]]
            rows.append({
                "job_file": row["job_file"],
                "precision_at_10": round(precision_at_k(predicted, relevant, 10), 4),
                "recall_at_10": round(recall_at_k(predicted, relevant, 10), 4),
                "hit_rate_at_10": round(hit_rate_at_k(predicted, relevant, 10), 4),
                "mrr": round(reciprocal_rank(predicted, relevant), 4),
                "latency_ms": round(latency_ms, 2),
            })

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return rows
