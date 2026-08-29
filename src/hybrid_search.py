import re


class HybridSearch:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    @staticmethod
    def extract_keywords(text):
        stop_words = {
            "the", "and", "with", "for", "that", "this", "from", "have", "years",
            "year", "experience", "candidate", "role", "will", "are", "our"
        }
        tokens = re.findall(r"[a-zA-Z][a-zA-Z+#.]{1,}", text.lower())
        return sorted({token for token in tokens if token not in stop_words})

    def search(self, job_description, k=10):
        results = self.vectorstore.similarity_search_with_score(
            job_description,
            k=max(k * 3, k),
        )
        keywords = set(self.extract_keywords(job_description))
        ranked = []

        for document, distance in results:
            text = document.page_content.lower()
            metadata_skills = set(
                skill.strip().lower()
                for skill in str(document.metadata.get("skills", "")).split(",")
                if skill.strip()
            )
            matched_keywords = {
                keyword for keyword in keywords
                if keyword in text or keyword in metadata_skills
            }
            semantic_score = 1.0 / (1.0 + float(distance))
            keyword_score = len(matched_keywords) / max(1, min(len(keywords), 20))
            hybrid_score = 0.75 * semantic_score + 0.25 * keyword_score

            ranked.append({
                "document": document,
                "semantic_score": semantic_score,
                "keyword_score": keyword_score,
                "hybrid_score": hybrid_score,
                "matched_keywords": sorted(matched_keywords),
            })

        ranked.sort(key=lambda item: item["hybrid_score"], reverse=True)
        return ranked[:k]
