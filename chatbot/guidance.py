"""Application guidance formatter and optional LLM RAG enhancement."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from chatbot.nlu import StudentProfile, extract_guidance_topic


class GuidanceProvider:
    """Provides structured scholarship application guidance (SOP, LOR, CV, Interview, Timeline)."""

    def __init__(self, data_path: Optional[Path] = None) -> None:
        if data_path is None:
            data_path = Path(__file__).resolve().parent.parent / "data" / "guidance.json"
        with open(data_path, "r", encoding="utf-8") as f:
            self.topics: Dict[str, Dict[str, Any]] = json.load(f)

    def get_guidance(self, query: str) -> Dict[str, Any]:
        topic_key = extract_guidance_topic(query)
        if topic_key and topic_key in self.topics:
            return {"topic": topic_key, **self.topics[topic_key]}

        # Default overview of available guidance topics
        return {
            "topic": "overview",
            "title": "Scholarship Application Guidance",
            "summary": "I can coach you on every part of your scholarship application:",
            "sections": [
                {
                    "heading": "Topics You Can Ask Me About",
                    "points": [
                        "Statement of Purpose (SOP) & essay structure",
                        "Letters of Recommendation (LOR) strategy",
                        "Essential Document Checklist (Transcripts, IELTS/TOEFL, GATE/GRE)",
                        "Interview Preparation & panel questions",
                        "12-Month Application Timeline & Academic CV tips",
                        "How to spot and avoid scholarship scams",
                    ],
                }
            ],
        }

    @staticmethod
    def format_guidance_text(guidance: Dict[str, Any]) -> str:
        lines = [f"**{guidance['title']}**", guidance["summary"], ""]
        for sec in guidance.get("sections", []):
            lines.append(f"**{sec['heading']}**")
            for pt in sec.get("points", []):
                lines.append(f"- {pt}")
            lines.append("")
        return "\n".join(lines).strip()


class OptionalLLMResponder:
    """Optional RAG enhancement using OpenAI or Gemini REST APIs via stdlib urllib (no extra packages needed).

    Activates only when OPENAI_API_KEY or GEMINI_API_KEY is present in environment variables.
    Falls back silently to deterministic local NLU responses on any error or when offline.
    """

    @staticmethod
    def is_configured() -> bool:
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY"))

    @staticmethod
    def enhance_reply(
        user_message: str,
        profile: StudentProfile,
        retrieved_scholarships: List[Dict[str, Any]],
        draft_reply: str,
    ) -> Optional[str]:
        gemini_key = os.getenv("GEMINI_API_KEY")
        openai_key = os.getenv("OPENAI_API_KEY")
        if not gemini_key and not openai_key:
            return None

        context_payload = {
            "student_profile": profile.to_dict(),
            "matched_scholarships": [
                {
                    "name": s.get("name"),
                    "provider": s.get("provider"),
                    "degrees": s.get("degrees"),
                    "funding_details": s.get("funding_details"),
                    "deadline_window": s.get("deadline_window"),
                    "min_gpa": s.get("min_gpa"),
                    "tips": s.get("tips"),
                    "url": s.get("url"),
                }
                for s in retrieved_scholarships[:4]
            ],
        }
        system_prompt = (
            "You are a helpful, accurate AI Scholarship Guidance Counselor. "
            "Use ONLY the provided matched scholarships and draft guidance facts; do not invent deadlines or amounts. "
            "Keep your reply concise, encouraging, and structured with clear bullet points and next steps."
        )
        full_prompt = (
            f"User question: {user_message}\n\n"
            f"Grounded data:\n{json.dumps(context_payload, indent=2)}\n\n"
            f"Baseline response:\n{draft_reply}"
        )

        if gemini_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}"
            body = {
                "contents": [{"parts": [{"text": f"{system_prompt}\n\n{full_prompt}"}]}],
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": 600},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=12) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    candidates = data.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts).strip()
                        if text:
                            return text
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError):
                return None

        if openai_key:
            url = "https://api.openai.com/v1/chat/completions"
            body = {
                "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": full_prompt},
                ],
                "temperature": 0.4,
                "max_tokens": 600,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {openai_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=12) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    choices = data.get("choices", [])
                    if choices:
                        text = choices[0].get("message", {}).get("content", "").strip()
                        if text:
                            return text
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError):
                return None

        return None
