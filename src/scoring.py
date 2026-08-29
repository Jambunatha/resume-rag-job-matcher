import re


def extract_required_years(job_description):
    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)",
        r"minimum\s+of\s+(\d+(?:\.\d+)?)",
    ]
    values = []
    for pattern in patterns:
        for match in re.finditer(pattern, job_description.lower()):
            values.append(float(match.group(1)))
    return max(values) if values else 0.0


class MatchScorer:
    def score(self, result, job_description):
        document = result["document"]
        metadata = document.metadata
        candidate_skills = {
            skill.strip().lower()
            for skill in str(metadata.get("skills", "")).split(",")
            if skill.strip()
        }
        jd_lower = job_description.lower()
        matched_skills = sorted(
            skill for skill in candidate_skills
            if skill in jd_lower
        )

        required_years = extract_required_years(job_description)
        candidate_years = float(metadata.get("experience_years", 0) or 0)
        experience_score = 1.0 if required_years == 0 else min(candidate_years / required_years, 1.0)

        semantic_score = min(result["semantic_score"], 1.0)
        keyword_score = min(result["keyword_score"], 1.0)

        score = (
            semantic_score * 50
            + keyword_score * 20
            + experience_score * 20
            + min(len(matched_skills) / 5, 1.0) * 10
        )
        score = round(max(0, min(100, score)))

        requirements_met = required_years == 0 or candidate_years >= required_years
        reasoning = (
            f"Semantic similarity and keyword overlap were combined. "
            f"Matched skills: {', '.join(matched_skills) if matched_skills else 'limited direct matches'}. "
            f"Experience: {candidate_years:g} years"
        )
        if required_years:
            reasoning += f" against {required_years:g} years requested."

        return {
            "match_score": score,
            "matched_skills": matched_skills,
            "requirements_met": requirements_met,
            "reasoning": reasoning,
        }
