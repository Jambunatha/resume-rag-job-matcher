import argparse
import json
from pathlib import Path

from src.config import (
    JOB_DESCRIPTION_DIRECTORY,
    OUTPUT_DIRECTORY,
    TOP_K,
)
from src.resume_rag import ResumeRAG
from src.job_matcher import JobMatcher
from evaluation.evaluator import Evaluator


def main():
    parser = argparse.ArgumentParser(description="Resume RAG Job Matching Engine")
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--job", type=str)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    if not any([args.build_index, args.job, args.evaluate]):
        parser.print_help()
        return

    rag = ResumeRAG()

    if args.build_index:
        summary = rag.build_vector_store()
        print(json.dumps(summary, indent=2))

    if args.job:
        job_path = Path(args.job)
        if not job_path.exists():
            raise FileNotFoundError(f"Job description not found: {job_path}")
        job_description = job_path.read_text(encoding="utf-8").strip()
        rag.load_vector_store()
        matcher = JobMatcher(rag.vectorstore)
        result = matcher.match(job_description, k=TOP_K)
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIRECTORY / "matching_results.json"
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))

    if args.evaluate:
        rag.load_vector_store()
        matcher = JobMatcher(rag.vectorstore)
        evaluator = Evaluator(
            matcher,
            Path("data/evaluation/ground_truth.csv"),
        )
        results = evaluator.evaluate(
            JOB_DESCRIPTION_DIRECTORY,
            OUTPUT_DIRECTORY / "evaluation_results.csv",
        )
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
