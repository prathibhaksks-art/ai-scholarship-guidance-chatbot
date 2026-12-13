"""Semantic + eligibility-based scholarship recommendation engine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from chatbot.nlu import HAS_SKLEARN, StudentProfile, _pure_tfidf_similarity

if HAS_SKLEARN:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

EUROPE_COUNTRIES = {"germany", "france", "netherlands", "spain", "italy", "sweden", "switzerland", "uk"}


@dataclass
class ScholarshipMatch:
    """Represents a ranked scholarship match with explanations."""

    scholarship: Dict[str, Any]
    score: float
    match_percent: int
    reasons: List[str]
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            **self.scholarship,
            "score": round(self.score, 3),
            "match_percent": self.match_percent,
            "reasons": self.reasons,
            "warnings": self.warnings,
        }


class ScholarshipRecommender:
    """Loads scholarships and ranks them using TF-IDF similarity and structured eligibility rules."""

    def __init__(self, data_path: Optional[Path] = None) -> None:
        if data_path is None:
            data_path = Path(__file__).resolve().parent.parent / "data" / "scholarships.json"
        with open(data_path, "r", encoding="utf-8") as f:
            self.scholarships: List[Dict[str, Any]] = json.load(f)

        self._corpus = [self._build_doc(s) for s in self.scholarships]
        self._vectorizer = None
        self._tfidf_matrix = None
        if HAS_SKLEARN:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            self._tfidf_matrix = self._vectorizer.fit_transform(self._corpus)

    @staticmethod
    def _build_doc(s: Dict[str, Any]) -> str:
        parts = [
            s.get("name", ""),
            s.get("provider", ""),
            " ".join(s.get("degrees", [])),
            " ".join(s.get("fields", [])),
            " ".join(s.get("countries", [])),
            " ".join(s.get("eligible_nationalities", [])),
            s.get("funding_type", ""),
            s.get("funding_details", ""),
            " ".join(s.get("tags", [])),
            s.get("summary", ""),
            s.get("tips", ""),
        ]
        return " ".join(parts).lower()

    def _semantic_scores(self, query: str) -> List[float]:
        if not query.strip():
            return [0.0] * len(self.scholarships)
        if HAS_SKLEARN and self._vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._vectorizer.transform([query.lower()])
            return [float(x) for x in cosine_similarity(q_vec, self._tfidf_matrix)[0]]
        return _pure_tfidf_similarity(query.lower(), self._corpus)

    def recommend(
        self,
        query: str,
        profile: Optional[StudentProfile] = None,
        top_k: int = 5,
    ) -> List[ScholarshipMatch]:
        """Rank scholarships combining semantic similarity and structured profile eligibility."""
        profile = profile or StudentProfile()

        # Enrich query with profile tokens so semantic similarity reinforces structured matching
        enriched_parts = [query]
        if profile.degree:
            enriched_parts.append(profile.degree)
        if profile.field:
            enriched_parts.append(profile.field)
        if profile.country:
            enriched_parts.append(profile.country)
        if profile.nationality:
            enriched_parts.append(profile.nationality)
        if profile.funding_preference == "full":
            enriched_parts.append("fully funded")
        if profile.focus_group:
            enriched_parts.append(profile.focus_group)

        sem_scores = self._semantic_scores(" ".join(enriched_parts))
        matches: List[ScholarshipMatch] = []

        for idx, s in enumerate(self.scholarships):
            reasons: List[str] = []
            warnings: List[str] = []
            struct_score = 0.0
            hard_mismatch = False

            degrees = [d.lower() for d in s.get("degrees", [])]
            fields = [f.lower() for f in s.get("fields", [])]
            countries = [c.lower() for c in s.get("countries", [])]
            nationalities = [n.lower() for n in s.get("eligible_nationalities", [])]
            tags = [t.lower() for t in s.get("tags", [])]

            # 1. Degree eligibility
            if profile.degree:
                if profile.degree in degrees:
                    struct_score += 0.30
                    reasons.append(f"Supports {profile.degree.title()} degree")
                else:
                    hard_mismatch = True
                    warnings.append(f"Only covers {', '.join(d.title() for d in degrees)} (not {profile.degree.title()})")

            # 2. Target country match
            if profile.country:
                target = profile.country.lower()
                country_hit = (
                    target in countries
                    or "international" in countries
                    or (target == "germany" and "europe" in countries)
                    or (target == "switzerland" and "europe" in countries)
                    or (target == "europe" and any(c in EUROPE_COUNTRIES for c in countries))
                )
                if country_hit:
                    struct_score += 0.28
                    reasons.append(f"Available for {target.upper() if len(target) <= 3 else target.title()}")
                else:
                    struct_score -= 0.25
                    warnings.append(f"Destination limited to: {', '.join(c.upper() if len(c) <= 3 else c.title() for c in countries)}")

            # 3. Nationality / origin check
            if profile.nationality:
                nat = profile.nationality.lower()
                if nat in nationalities or "all" in nationalities or "international" in nationalities:
                    struct_score += 0.12
                    if nat in nationalities:
                        reasons.append(f"Explicitly open to {nat.title()} applicants")
                elif nat == "uk" and "non-uk" in nationalities:
                    hard_mismatch = True
                    warnings.append("Open only to non-UK citizens")
                else:
                    struct_score -= 0.15
                    warnings.append("Check country-specific nationality eligibility")

            # 4. Field of study match
            if profile.field:
                fld = profile.field.lower()
                if fld in fields or "all" in fields or (fld in {"machine learning", "natural language processing", "computer vision", "data science"} and "artificial intelligence" in fields):
                    struct_score += 0.22
                    reasons.append(f"Covers {fld.title()}")
                elif "computer science" in fields or "stem" in fields:
                    struct_score += 0.12
                    reasons.append("Covers CS / STEM tracks")

            # 5. GPA check
            min_gpa = s.get("min_gpa")
            if profile.gpa is not None and min_gpa is not None:
                if profile.gpa >= float(min_gpa):
                    struct_score += 0.12
                    reasons.append(f"Meets GPA guideline ({min_gpa}+)")
                else:
                    gap = float(min_gpa) - profile.gpa
                    if gap > 0.45:
                        struct_score -= 0.20
                    else:
                        struct_score -= 0.08
                    warnings.append(f"Typically expects {min_gpa:.1f}+ GPA (your profile: {profile.gpa:.2f})")

            # 6. Funding preference
            if profile.funding_preference == "full":
                if s.get("funding_type") == "full":
                    struct_score += 0.15
                    reasons.append("Fully funded")
                else:
                    struct_score -= 0.10
                    warnings.append("Partial funding / fixed grant")

            # 7. Diversity / women focus
            if profile.focus_group:
                fg = profile.focus_group.lower()
                if fg in nationalities or fg in tags:
                    struct_score += 0.18
                    reasons.append(f"Prioritizes {fg} in tech/STEM")

            # Combine semantic & structured signals
            total_score = (0.45 * sem_scores[idx]) + struct_score
            if hard_mismatch:
                total_score -= 0.80

            # Normalize into a clean 0-99 display percentage
            raw_pct = int(round(max(15.0, min(99.0, 48.0 + total_score * 48.0))))
            if not reasons:
                reasons.append(f"{s.get('funding_type', 'merit').title()} funding in {', '.join(s.get('fields', [])[:2]).title()}")

            matches.append(
                ScholarshipMatch(
                    scholarship=s,
                    score=total_score,
                    match_percent=raw_pct,
                    reasons=reasons,
                    warnings=warnings,
                )
            )

        matches.sort(key=lambda m: (len([w for w in m.warnings if "Only covers" in w]) > 0, -m.score))
        # Filter out hard degree mismatches unless there are too few matches
        strict = [m for m in matches if not any("Only covers" in w for w in m.warnings)]
        chosen = strict[:top_k] if len(strict) >= min(top_k, 2) else matches[:top_k]
        return chosen

    def find_by_query(self, query: str, limit: int = 2) -> List[Dict[str, Any]]:
        """Find the closest scholarship(s) matching a user's scholarship name query."""
        q = query.lower()
        exact_hits: List[tuple[int, Dict[str, Any]]] = []
        for s in self.scholarships:
            name = s["name"].lower()
            sid = s["id"].lower().replace("-", " ")
            score = 0
            for token in q.split():
                if len(token) >= 3 and (token in name or token in sid or token in s["provider"].lower()):
                    score += 1
            if score > 0:
                exact_hits.append((score, s))

        if exact_hits:
            exact_hits.sort(key=lambda x: -x[0])
            return [item[1] for item in exact_hits[:limit]]

        sem_scores = self._semantic_scores(q)
        ranked = sorted(zip(sem_scores, self.scholarships), key=lambda x: -x[0])
        return [item[1] for item in ranked[:limit] if item[0] > 0.05]

    def list_all(self) -> List[Dict[str, Any]]:
        return list(self.scholarships)
