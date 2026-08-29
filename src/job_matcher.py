from pathlib import Path

from .hybrid_search import HybridSearch
from .scoring import MatchScorer


class JobMatcher:
    def __init__(self, vectorstore):
        self.hybrid_search = HybridSearch(vectorstore)
        self.scorer = MatchScorer()

    def match(self, job_description, k=10):
        if not job_description or not job_description.strip():
            raise ValueError("Job description cannot be empty.")

        raw_results = self.hybrid_search.search(job_description, k=k)
        candidates = {}

        for result in raw_results:
            document = result["document"]
            path = document.metadata.get("resume_path", "unknown")
            if path not in candidates:
                candidates[path] = {
                    "candidate_name": document.metadata.get("candidate_name", Path(path).stem),
                    "resume_path": path,
                    "documents": [],
                    "result": result,
                }
            candidates[path]["documents"].append(document)

        matches = []
        for candidate in candidates.values():
            scored = self.scorer.score(candidate["result"], job_description)
            if not scored["requirements_met"]:
                continue

            excerpts = []
            for document in candidate["documents"][:2]:
                excerpt = " ".join(document.page_content.split())
                excerpts.append(excerpt[:350])

            matches.append({
                "candidate_name": candidate["candidate_name"],
                "resume_path": candidate["resume_path"],
                "match_score": scored["match_score"],
                "matched_skills": scored["matched_skills"],
                "relevant_excerpts": excerpts,
                "reasoning": scored["reasoning"],
            })

        matches.sort(key=lambda item: item["match_score"], reverse=True)
        return {
            "job_description": job_description,
            "top_matches": matches[:k],
        }
