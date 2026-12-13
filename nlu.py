"""Natural Language Understanding (NLU) module for intent detection and student profile extraction."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    HAS_SKLEARN = False


@dataclass
class StudentProfile:
    """Tracks the student's academic background and scholarship preferences."""

    degree: Optional[str] = None          # bachelors | masters | phd
    field: Optional[str] = None           # artificial intelligence | machine learning | data science | ...
    country: Optional[str] = None         # target study destination: usa | uk | germany | india | europe | ...
    nationality: Optional[str] = None     # applicant citizenship/origin: india | international | ...
    gpa: Optional[float] = None           # normalized to 4.0 scale
    gpa_raw: Optional[str] = None         # original user string e.g. "8.5 CGPA"
    funding_preference: Optional[str] = None  # full | partial
    focus_group: Optional[str] = None     # women | underrepresented

    def to_dict(self) -> Dict[str, Optional[object]]:
        return asdict(self)

    def has_any(self) -> bool:
        return any(
            getattr(self, attr) is not None
            for attr in (
                "degree",
                "field",
                "country",
                "nationality",
                "gpa",
                "funding_preference",
                "focus_group",
            )
        )

    def summary_parts(self) -> List[str]:
        parts: List[str] = []
        if self.degree:
            parts.append(f"Degree: {self.degree.title()}")
        if self.field:
            parts.append(f"Field: {self.field.title()}")
        if self.country:
            parts.append(f"Target Country: {self.country.upper() if len(self.country) <= 3 else self.country.title()}")
        if self.nationality:
            parts.append(f"Origin: {self.nationality.title()}")
        if self.gpa is not None:
            raw = f" ({self.gpa_raw})" if self.gpa_raw else ""
            parts.append(f"GPA: {self.gpa:.2f}/4.0{raw}")
        if self.funding_preference:
            parts.append(f"Funding: {self.funding_preference.title()}")
        if self.focus_group:
            parts.append(f"Group: {self.focus_group.title()}")
        return parts


INTENT_EXEMPLARS: Dict[str, List[str]] = {
    "greeting": [
        "hi",
        "hello",
        "hey there",
        "good morning",
        "good evening",
        "hi chatbot",
        "namaste",
    ],
    "help": [
        "what can you do",
        "help me",
        "how do you work",
        "commands",
        "show options",
        "guide me",
    ],
    "find_scholarships": [
        "find scholarships for ai masters",
        "recommend fully funded scholarships in europe",
        "scholarships for indian students in usa",
        "what scholarships can i apply for with 3.7 gpa",
        "looking for phd fellowships in machine learning",
        "women in tech scholarships for computer science",
        "show me scholarships for btech artificial intelligence",
        "list data science scholarships in germany",
        "which scholarships match my profile",
    ],
    "scholarship_details": [
        "tell me more about erasmus mundus",
        "eligibility for google deepmind scholarship",
        "what is the deadline for chevening",
        "funding details of daad scholarship",
        "how to apply for knight hennessy",
        "requirements for mbzuai scholarship",
        "details about reliance foundation scholarship",
    ],
    "compare_scholarships": [
        "compare chevening and fulbright",
        "difference between erasmus mundus and daad",
        "which is better gates cambridge or knight hennessy",
        "compare nvidia and microsoft phd fellowship",
    ],
    "guidance": [
        "how to write a strong sop",
        "statement of purpose tips",
        "tips for letters of recommendation lor",
        "what documents are needed for scholarship",
        "how to prepare for scholarship interview",
        "when should i start applying timeline",
        "how to write an academic cv resume",
        "how to avoid scholarship scams",
    ],
    "show_profile": [
        "show my profile",
        "what is my current profile",
        "view my details",
        "my saved preferences",
    ],
    "reset_profile": [
        "reset my profile",
        "clear my profile",
        "start over",
        "forget my details",
    ],
    "farewell": [
        "bye",
        "goodbye",
        "thank you bye",
        "see you later",
        "exit",
        "quit",
    ],
}


DEGREE_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(phd|ph\.d|doctorate|doctoral|dphil)\b", "phd"),
    (r"\b(master'?s?|msc|m\.sc|ms|m\.s|mtech|m\.tech|mphil|postgrad(?:uate)?|pg)\b", "masters"),
    (r"\b(bachelor'?s?|bsc|b\.sc|bs|b\.s|btech|b\.tech|be|b\.e|undergrad(?:uate)?|ug|class 12|high school)\b", "bachelors"),
]

FIELD_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(artificial intelligence|ai)\b", "artificial intelligence"),
    (r"\b(machine learning|ml|deep learning)\b", "machine learning"),
    (r"\b(natural language processing|nlp|llm)\b", "natural language processing"),
    (r"\b(computer vision|cv)\b", "computer vision"),
    (r"\b(data science|analytics|big data)\b", "data science"),
    (r"\b(robotics|autonomous)\b", "robotics"),
    (r"\b(cyber\s?security|infosec)\b", "cybersecurity"),
    (r"\b(computer science|cs|software engineering|computing)\b", "computer science"),
    (r"\b(stem|engineering|math(?:ematics)?|statistics)\b", "stem"),
]

COUNTRY_ALIASES: Dict[str, List[str]] = {
    "usa": [r"\busa\b", r"\bu\.s\.a?\b", r"\bunited states\b", r"\bamerica\b"],
    "uk": [r"\buk\b", r"\bu\.k\.?\b", r"\bunited kingdom\b", r"\bbritain\b", r"\bengland\b", r"\bcambridge\b", r"\boxford\b"],
    "germany": [r"\bgermany\b", r"\bgerman\b"],
    "europe": [r"\beurope\b", r"\beuropean\b", r"\beu\b"],
    "canada": [r"\bcanada\b", r"\bcanadian\b"],
    "india": [r"\bindia\b", r"\bindian\b"],
    "switzerland": [r"\bswitzerland\b", r"\bswiss\b", r"\bzurich\b"],
    "uae": [r"\buae\b", r"\babu dhabi\b", r"\bdubai\b", r"\bmiddle east\b"],
    "japan": [r"\bjapan\b", r"\bjapanese\b"],
    "australia": [r"\baustralia\b", r"\baustralian\b"],
}

SCHOLARSHIP_KEYWORDS = [
    "deepmind",
    "generation google",
    "nvidia",
    "microsoft research",
    "erasmus",
    "daad",
    "fulbright",
    "chevening",
    "knight-hennessy",
    "knight hennessy",
    "gates cambridge",
    "eth zurich",
    "esop",
    "mbzuai",
    "reliance",
    "jn tata",
    "j.n. tata",
    "inlaks",
    "inspire",
    "palantir",
    "mext",
    "vanier",
    "pragati",
    "aicte",
    "australia awards",
]

GUIDANCE_TOPICS = {
    "sop": ["sop", "statement of purpose", "essay", "essays", "motivation letter", "personal statement"],
    "lor": ["lor", "recommendation", "referee", "reference letter", "recommender"],
    "documents": ["document", "documents", "checklist", "transcript", "ielts", "toefl", "gre", "gate", "passport"],
    "interview": ["interview", "panel", "mock interview"],
    "timeline": ["timeline", "when to apply", "roadmap", "schedule", "months prior"],
    "cv": ["cv", "resume", "portfolio", "github"],
    "scams": ["scam", "fake", "fraud", "legit", "scams"],
}


def _pure_tfidf_similarity(query: str, corpus: List[str]) -> List[float]:
    """Pure-Python fallback cosine similarity over token counts if sklearn is absent."""
    def tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    q_tokens = Counter(tokenize(query))
    if not q_tokens:
        return [0.0] * len(corpus)

    docs_tokens = [Counter(tokenize(doc)) for doc in corpus]
    n_docs = len(corpus) + 1
    df: Counter[str] = Counter()
    for tok in q_tokens:
        df[tok] += 1
    for doc_tok in docs_tokens:
        for tok in doc_tok:
            df[tok] += 1

    def vec(counts: Counter[str]) -> Dict[str, float]:
        return {
            t: (1.0 + math.log(c)) * math.log((n_docs + 1) / (df[t] + 1) + 1.0)
            for t, c in counts.items()
        }

    q_vec = vec(q_tokens)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
    scores: List[float] = []
    for doc_tok in docs_tokens:
        d_vec = vec(doc_tok)
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        dot = sum(q_vec.get(t, 0.0) * v for t, v in d_vec.items())
        scores.append(dot / (q_norm * d_norm))
    return scores


class IntentClassifier:
    """Hybrid TF-IDF + rule-based intent classifier."""

    def __init__(self) -> None:
        self._labels: List[str] = []
        self._texts: List[str] = []
        for intent, examples in INTENT_EXEMPLARS.items():
            for ex in examples:
                self._labels.append(intent)
                self._texts.append(ex)

        self._vectorizer = None
        self._matrix = None
        if HAS_SKLEARN:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            self._matrix = self._vectorizer.fit_transform(self._texts)

    def predict(self, text: str) -> Tuple[str, float]:
        """Return (intent_name, confidence_score)."""
        cleaned = text.strip().lower()
        if not cleaned:
            return "help", 1.0

        # Deterministic high-confidence rules for crisp commands & unambiguous patterns
        if re.fullmatch(r"(hi|hello|hey|namaste|good morning|good afternoon|good evening)[!.\s]*", cleaned):
            return "greeting", 0.99
        if re.fullmatch(r"(bye|goodbye|exit|quit|see you|thanks bye)[!.\s]*", cleaned):
            return "farewell", 0.99
        if any(phrase in cleaned for phrase in ("reset profile", "clear profile", "reset my profile", "clear my profile", "start over")):
            return "reset_profile", 0.98
        if any(phrase in cleaned for phrase in ("show profile", "my profile", "current profile", "view profile")):
            return "show_profile", 0.98
        if "compare" in cleaned or "difference between" in cleaned or " vs " in cleaned:
            return "compare_scholarships", 0.95

        # Guidance topic match
        for topic_kws in GUIDANCE_TOPICS.values():
            if any(re.search(rf"\b{re.escape(kw)}\b", cleaned) for kw in topic_kws):
                # Unless user is clearly asking to find scholarships using e.g. "gate" score
                if not any(w in cleaned for w in ("find scholarship", "recommend", "scholarships for", "match my")):
                    return "guidance", 0.92

        # Specific scholarship details check
        has_named_scholarship = any(kw in cleaned for kw in SCHOLARSHIP_KEYWORDS)
        if has_named_scholarship and any(
            w in cleaned for w in ("about", "deadline", "eligib", "apply", "require", "stipend", "funding", "details", "tell me", "what is")
        ):
            return "scholarship_details", 0.92

        # TF-IDF similarity against intent exemplars
        if HAS_SKLEARN and self._vectorizer is not None and self._matrix is not None:
            q_vec = self._vectorizer.transform([cleaned])
            sims = cosine_similarity(q_vec, self._matrix)[0]
        else:
            sims = _pure_tfidf_similarity(cleaned, self._texts)

        best_idx = max(range(len(sims)), key=lambda i: sims[i])
        best_score = float(sims[best_idx])
        best_intent = self._labels[best_idx]

        # If profile info or scholarship terms appear, prefer find_scholarships over weak guesses
        if best_score < 0.25:
            updates = extract_profile_updates(text)
            if updates or any(w in cleaned for w in ("scholarship", "fellowship", "grant", "funding", "study")):
                return "find_scholarships", 0.70
            if has_named_scholarship:
                return "scholarship_details", 0.75
            return "find_scholarships", 0.50

        return best_intent, round(best_score, 3)


def extract_guidance_topic(text: str) -> Optional[str]:
    """Identify which guidance topic (sop, lor, documents, etc.) the user is asking about."""
    cleaned = text.lower()
    for topic, keywords in GUIDANCE_TOPICS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", cleaned) for kw in keywords):
            return topic
    return None


def _parse_gpa(text: str) -> Tuple[Optional[float], Optional[str]]:
    """Extract GPA (4.0 scale), CGPA (10-point scale), or percentage and normalize to 4.0."""
    cleaned = text.lower()

    # e.g. "3.7/4", "gpa 3.8", "3.6 gpa"
    m4 = re.search(r"(?:gpa\s*(?:of|is|:)?\s*)(\d(?:\.\d{1,2})?)|(\d(?:\.\d{1,2})?)\s*(?:/\s*4(?:\.0)?|\bgpa\b)", cleaned)
    if m4:
        val_str = m4.group(1) or m4.group(2)
        val = float(val_str)
        if 0.0 < val <= 4.0:
            return round(val, 2), f"{val_str}/4.0"
        if 4.0 < val <= 10.0:
            return round((val / 10.0) * 4.0, 2), f"{val_str}/10"

    # e.g. "8.5 cgpa", "cgpa 8.9", "8.2/10"
    m10 = re.search(r"(?:cgpa\s*(?:of|is|:)?\s*)(\d{1,2}(?:\.\d{1,2})?)|(\d{1,2}(?:\.\d{1,2})?)\s*(?:/\s*10(?:\.0)?|\bcgpa\b)", cleaned)
    if m10:
        val_str = m10.group(1) or m10.group(2)
        val = float(val_str)
        if 4.0 < val <= 10.0:
            return round((val / 10.0) * 4.0, 2), f"{val_str} CGPA"
        if 0.0 < val <= 4.0:
            return round(val, 2), f"{val_str}/4.0"

    # e.g. "85%", "82 percent"
    mpct = re.search(r"\b(\d{2,3}(?:\.\d{1,2})?)\s*(?:%|percent\b)", cleaned)
    if mpct:
        pct = float(mpct.group(1))
        if 35.0 <= pct <= 100.0:
            norm = min(4.0, max(1.0, round((pct / 100.0) * 4.0, 2)))
            return norm, f"{mpct.group(1)}%"

    return None, None


def extract_profile_updates(text: str) -> Dict[str, object]:
    """Extract structured profile attributes mentioned in a user's message."""
    cleaned = text.lower()
    updates: Dict[str, object] = {}

    # Degree
    for pattern, degree in DEGREE_PATTERNS:
        if re.search(pattern, cleaned):
            updates["degree"] = degree
            break

    # Field
    for pattern, field_name in FIELD_PATTERNS:
        if re.search(pattern, cleaned):
            updates["field"] = field_name
            break

    # Origin / nationality vs Target study country
    # Patterns like "from India", "Indian student", "citizen of India"
    nationality_hit: Optional[str] = None
    m_origin = re.search(
        r"(?:i am|i'm|from|citizen of|national of|resident of)\s+(india|usa|uk|germany|canada|australia|japan|uae|europe)\b",
        cleaned,
    )
    if m_origin:
        nationality_hit = m_origin.group(1)
    elif re.search(r"\bindian\b", cleaned):
        nationality_hit = "india"

    if nationality_hit:
        updates["nationality"] = nationality_hit

    # Target destination patterns like "study in Germany", "in the UK", "to USA", "abroad"
    destination_hit: Optional[str] = None
    m_dest = re.search(
        r"(?:study in|go to|in|to|for studying in)\s+(?:the\s+)?(usa|u\.s\.a?|united states|uk|u\.k\.?|united kingdom|germany|europe|canada|india|switzerland|uae|japan|australia)\b",
        cleaned,
    )
    if m_dest:
        raw_dest = m_dest.group(1)
        for canonical, patterns in COUNTRY_ALIASES.items():
            if any(re.search(p, raw_dest) for p in patterns):
                destination_hit = canonical
                break

    if not destination_hit:
        # Check any country mention that wasn't purely the nationality phrase
        for canonical, patterns in COUNTRY_ALIASES.items():
            if canonical == nationality_hit and re.search(r"\b(abroad|overseas|international)\b", cleaned):
                continue
            for pat in patterns:
                if re.search(pat, cleaned):
                    # Avoid overriding nationality as destination when user says "I am an Indian student"
                    if canonical == nationality_hit and re.search(r"\b(i am|i'm|from)\s+.*\b(india|indian)\b", cleaned) and not re.search(r"\bin india\b", cleaned):
                        continue
                    destination_hit = canonical
                    break
            if destination_hit:
                break

    if destination_hit:
        updates["country"] = destination_hit

    # GPA
    gpa_val, gpa_raw = _parse_gpa(cleaned)
    if gpa_val is not None:
        updates["gpa"] = gpa_val
        updates["gpa_raw"] = gpa_raw

    # Funding preference
    if re.search(r"\b(fully funded|full funding|100% funded|full scholarship|full tuition)\b", cleaned):
        updates["funding_preference"] = "full"
    elif re.search(r"\b(partial|grant|loan)\b", cleaned):
        updates["funding_preference"] = "partial"

    # Focus group
    if re.search(r"\b(women|woman|female|girl|girls)\b", cleaned):
        updates["focus_group"] = "women"
    elif re.search(r"\b(underrepresented|minority|diversity)\b", cleaned):
        updates["focus_group"] = "underrepresented"

    return updates
