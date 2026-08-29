import re
from pathlib import Path


class MetadataExtractor:
    SKILL_PATTERNS = [
        "python", "java", "spring boot", "spring", "sql", "mysql", "postgresql",
        "aws", "azure", "docker", "kubernetes", "react", "angular", "javascript",
        "machine learning", "deep learning", "data analysis", "pandas", "numpy",
        "faiss", "langchain", "microservices", "rest api", "git", "jenkins"
    ]

    def extract_metadata(self, text, path):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        name = lines[0] if lines else Path(path).stem

        lower_text = text.lower()
        skills = sorted({
            skill for skill in self.SKILL_PATTERNS
            if re.search(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", lower_text)
        })

        years = self._extract_experience_years(text)
        education = self._extract_education(text)

        return {
            "candidate_name": name[:100],
            "resume_path": str(path),
            "skills": ", ".join(skills),
            "experience_years": years,
            "education": education,
        }

    def _extract_experience_years(self, text):
        patterns = [
            r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)\s+(?:of\s+)?experience",
            r"experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)",
        ]
        values = []
        for pattern in patterns:
            for match in re.finditer(pattern, text.lower()):
                values.append(float(match.group(1)))
        return max(values) if values else 0.0

    def _extract_education(self, text):
        lower_text = text.lower()
        degrees = [
            ("PhD", "ph.d"),
            ("PhD", "doctor of philosophy"),
            ("Masters", "master"),
            ("MBA", "mba"),
            ("Bachelors", "bachelor"),
            ("B.Tech", "b.tech"),
            ("B.E.", "b.e."),
        ]
        for label, keyword in degrees:
            if keyword in lower_text:
                return label
        return "Not specified"
