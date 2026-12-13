"""Main conversational orchestrator for the AI Scholarship Guidance Chatbot."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from chatbot.guidance import GuidanceProvider, OptionalLLMResponder
from chatbot.nlu import (
    IntentClassifier,
    StudentProfile,
    extract_profile_updates,
)
from chatbot.recommender import ScholarshipMatch, ScholarshipRecommender


@dataclass
class ChatResponse:
    """Structured response returned by the chatbot for both CLI and Web UI."""

    reply: str
    intent: str
    confidence: float
    profile: Dict[str, Any]
    scholarships: List[Dict[str, Any]] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ScholarshipChatbot:
    """Stateful conversational AI Scholarship Guidance assistant."""

    def __init__(self, use_llm: bool = True) -> None:
        self.classifier = IntentClassifier()
        self.recommender = ScholarshipRecommender()
        self.guidance = GuidanceProvider()
        self.use_llm = use_llm
        self.profile = StudentProfile()
        self.history: List[Dict[str, str]] = []
        self.last_matches: List[Dict[str, Any]] = []

    def reset(self) -> ChatResponse:
        """Clear saved profile and conversation history."""
        self.profile = StudentProfile()
        self.history.clear()
        self.last_matches.clear()
        return ChatResponse(
            reply="Your student profile and conversation context have been cleared. Tell me your degree level, field (e.g., AI/ML), target country, and GPA to get fresh recommendations!",
            intent="reset_profile",
            confidence=1.0,
            profile=self.profile.to_dict(),
            suggestions=[
                "Find fully funded AI Masters scholarships in Europe",
                "I am from India with 8.6 CGPA looking for PhD in USA",
                "How do I write a strong SOP?",
            ],
        )

    def update_profile(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Update profile fields explicitly (e.g., from Web UI sidebar)."""
        allowed = {
            "degree",
            "field",
            "country",
            "nationality",
            "gpa",
            "gpa_raw",
            "funding_preference",
            "focus_group",
        }
        for key, val in updates.items():
            if key in allowed:
                if val == "" or val is None:
                    setattr(self.profile, key, None)
                elif key == "gpa":
                    try:
                        gpa_num = float(val)
                        if gpa_num > 4.0 and gpa_num <= 10.0:
                            self.profile.gpa = round((gpa_num / 10.0) * 4.0, 2)
                            self.profile.gpa_raw = f"{gpa_num}/10"
                        else:
                            self.profile.gpa = round(min(4.0, max(0.0, gpa_num)), 2)
                            self.profile.gpa_raw = f"{self.profile.gpa:.2f}/4.0"
                    except (TypeError, ValueError):
                        pass
                else:
                    setattr(self.profile, key, str(val).strip().lower())
        return self.profile.to_dict()

    def _apply_extracted_profile(self, message: str) -> List[str]:
        updates = extract_profile_updates(message)
        changed: List[str] = []
        for key, val in updates.items():
            if getattr(self.profile, key) != val:
                setattr(self.profile, key, val)
                if key != "gpa_raw":
                    changed.append(key)
        return changed

    def reply(self, user_message: str) -> ChatResponse:
        """Process a user message and return a structured ChatResponse."""
        text = (user_message or "").strip()
        if not text:
            return ChatResponse(
                reply="Please type a question—for example, ask for AI scholarships matching your degree and GPA, or ask for SOP/LOR tips.",
                intent="help",
                confidence=1.0,
                profile=self.profile.to_dict(),
                suggestions=[
                    "Find AI Masters scholarships in Germany",
                    "Scholarships for Indian B.Tech CS students",
                    "What documents do I need?",
                ],
            )

        self.history.append({"role": "user", "content": text})
        intent, confidence = self.classifier.predict(text)
        changed_fields = self._apply_extracted_profile(text)

        if intent == "reset_profile":
            resp = self.reset()
            self.history.append({"role": "assistant", "content": resp.reply})
            return resp

        if intent == "greeting":
            resp = self._handle_greeting()
        elif intent == "farewell":
            resp = ChatResponse(
                reply="Best of luck with your scholarship applications! Come back anytime if you need help refining your shortlist, SOP, or interview prep.",
                intent="farewell",
                confidence=confidence,
                profile=self.profile.to_dict(),
                suggestions=["Start a new search", "Show my profile"],
            )
        elif intent == "help":
            resp = self._handle_help()
        elif intent == "show_profile":
            resp = self._handle_show_profile()
        elif intent == "guidance":
            resp = self._handle_guidance(text, confidence)
        elif intent == "scholarship_details":
            resp = self._handle_details(text, confidence)
        elif intent == "compare_scholarships":
            resp = self._handle_compare(text, confidence)
        else:
            resp = self._handle_find(text, confidence, changed_fields)

        if self.use_llm and OptionalLLMResponder.is_configured() and intent in {
            "find_scholarships",
            "scholarship_details",
            "compare_scholarships",
            "guidance",
        }:
            enhanced = OptionalLLMResponder.enhance_reply(
                user_message=text,
                profile=self.profile,
                retrieved_scholarships=resp.scholarships or self.last_matches,
                draft_reply=resp.reply,
            )
            if enhanced:
                resp.reply = enhanced

        self.history.append({"role": "assistant", "content": resp.reply})
        return resp

    def _handle_greeting(self) -> ChatResponse:
        return ChatResponse(
            reply=(
                "Hello! I'm your **AI Scholarship Guidance Assistant**.\n\n"
                "Tell me a bit about your background (degree level, field like AI/ML/Data Science, target country, and GPA/CGPA), "
                "and I'll recommend matching scholarships, explain eligibility, and guide you on SOPs, LORs, and timelines."
            ),
            intent="greeting",
            confidence=0.99,
            profile=self.profile.to_dict(),
            suggestions=[
                "Find fully funded AI Masters scholarships",
                "I'm from India with 8.5 CGPA looking for PhD in AI",
                "How do I write a winning SOP?",
                "Women in AI & Tech scholarships",
            ],
        )

    def _handle_help(self) -> ChatResponse:
        return ChatResponse(
            reply=(
                "Here is how I can help you:\n"
                "- **Personalized Scholarship Matching**: Share your degree (Bachelors/Masters/PhD), field, country, nationality, and GPA/CGPA.\n"
                "- **Deep Dives & Comparisons**: Ask *\"Tell me about Erasmus Mundus\"* or *\"Compare Chevening and Fulbright\"*.\n"
                "- **Application Coaching**: Ask about **SOPs**, **LORs**, **Document Checklists**, **Academic CVs**, **Interviews**, **Timelines**, or **Avoiding Scams**.\n"
                "- **Profile Controls**: Say *\"Show my profile\"* or *\"Reset my profile\"* anytime."
            ),
            intent="help",
            confidence=1.0,
            profile=self.profile.to_dict(),
            suggestions=[
                "Find AI scholarships for Masters in Europe",
                "Compare DAAD and Erasmus Mundus",
                "Show essential document checklist",
            ],
        )

    def _handle_show_profile(self) -> ChatResponse:
        parts = self.profile.summary_parts()
        if not parts:
            msg = "Your student profile is currently empty. Tell me your degree, field, target country, or GPA to save it!"
        else:
            msg = "**Your Current Student Profile**\n" + "\n".join(f"- {p}" for p in parts)
        return ChatResponse(
            reply=msg,
            intent="show_profile",
            confidence=0.98,
            profile=self.profile.to_dict(),
            suggestions=[
                "Find scholarships matching my profile",
                "Reset my profile",
            ],
        )

    def _handle_guidance(self, text: str, confidence: float) -> ChatResponse:
        g = self.guidance.get_guidance(text)
        formatted = self.guidance.format_guidance_text(g)
        return ChatResponse(
            reply=formatted,
            intent="guidance",
            confidence=confidence,
            profile=self.profile.to_dict(),
            suggestions=[
                "How to prepare for scholarship interviews?",
                "What documents do I need?",
                "Find scholarships matching my profile",
            ],
        )

    def _handle_details(self, text: str, confidence: float) -> ChatResponse:
        hits = self.recommender.find_by_query(text, limit=1)
        if not hits:
            return self._handle_find(text, confidence, [])

        s = hits[0]
        self.last_matches = [s]
        reqs = "\n".join(f"- {r}" for r in s.get("requirements", []))
        reply = (
            f"**{s['name']}** ({s['provider']})\n"
            f"{s['summary']}\n\n"
            f"- **Degrees**: {', '.join(d.title() for d in s['degrees'])}\n"
            f"- **Target Countries**: {', '.join(c.upper() if len(c) <= 3 else c.title() for c in s['countries'])}\n"
            f"- **Funding ({s['funding_type'].title()})**: {s['funding_details']}\n"
            f"- **Typical GPA Guideline**: {s['min_gpa']}+ / 4.0\n"
            f"- **Deadline Window**: {s['deadline_window']}\n\n"
            f"**Key Requirements**\n{reqs}\n\n"
            f"**Pro Tip**: {s['tips']}\n"
            f"**Official Portal**: {s['url']}"
        )
        return ChatResponse(
            reply=reply,
            intent="scholarship_details",
            confidence=confidence,
            profile=self.profile.to_dict(),
            scholarships=[{**s, "match_percent": 95, "reasons": ["Direct lookup"], "warnings": []}],
            suggestions=[
                "How do I write an SOP for this?",
                "Show essential document checklist",
                "Find similar AI scholarships",
            ],
        )

    def _handle_compare(self, text: str, confidence: float) -> ChatResponse:
        # Try matching two halves around 'and' / 'vs'
        parts = [p.strip() for p in text.replace(" vs ", " and ").split(" and ") if p.strip()]
        found: List[Dict[str, Any]] = []
        seen_ids = set()
        for part in parts:
            for item in self.recommender.find_by_query(part, limit=1):
                if item["id"] not in seen_ids:
                    found.append(item)
                    seen_ids.add(item["id"])
        if len(found) < 2:
            for item in self.recommender.find_by_query(text, limit=2):
                if item["id"] not in seen_ids:
                    found.append(item)
                    seen_ids.add(item["id"])

        if len(found) < 2:
            return ChatResponse(
                reply="Please name two scholarships to compare—for example: *\"Compare Chevening and Fulbright\"* or *\"Compare Erasmus Mundus and DAAD\"*.",
                intent="compare_scholarships",
                confidence=confidence,
                profile=self.profile.to_dict(),
                suggestions=["Compare Chevening and Fulbright", "Compare Erasmus Mundus and DAAD"],
            )

        a, b = found[0], found[1]
        self.last_matches = [a, b]
        reply = (
            f"**Comparison: {a['name']} vs. {b['name']}**\n\n"
            f"1. **{a['name']}** ({a['provider']})\n"
            f"   - Degrees: {', '.join(d.title() for d in a['degrees'])} | Countries: {', '.join(c.upper() if len(c) <= 3 else c.title() for c in a['countries'])}\n"
            f"   - Funding ({a['funding_type'].title()}): {a['funding_details']}\n"
            f"   - Deadline: {a['deadline_window']} | Min GPA: {a['min_gpa']}\n\n"
            f"2. **{b['name']}** ({b['provider']})\n"
            f"   - Degrees: {', '.join(d.title() for d in b['degrees'])} | Countries: {', '.join(c.upper() if len(c) <= 3 else c.title() for c in b['countries'])}\n"
            f"   - Funding ({b['funding_type'].title()}): {b['funding_details']}\n"
            f"   - Deadline: {b['deadline_window']} | Min GPA: {b['min_gpa']}\n\n"
            f"**Selection Tip**: {a['name']} highlights '{a['tips'][:95]}...', whereas {b['name']} emphasizes '{b['tips'][:95]}...'."
        )
        return ChatResponse(
            reply=reply,
            intent="compare_scholarships",
            confidence=confidence,
            profile=self.profile.to_dict(),
            scholarships=[
                {**a, "match_percent": 90, "reasons": ["Compared option A"], "warnings": []},
                {**b, "match_percent": 90, "reasons": ["Compared option B"], "warnings": []},
            ],
            suggestions=[
                f"Tell me more about {a['name']}",
                f"Tell me more about {b['name']}",
                "How do I prepare my SOP?",
            ],
        )

    def _handle_find(self, text: str, confidence: float, changed_fields: List[str]) -> ChatResponse:
        matches: List[ScholarshipMatch] = self.recommender.recommend(text, self.profile, top_k=5)
        serialized = [m.to_dict() for m in matches]
        self.last_matches = serialized

        header_parts: List[str] = []
        if changed_fields and self.profile.has_any():
            header_parts.append("Updated your profile (" + ", ".join(self.profile.summary_parts()) + ").")
        elif self.profile.has_any():
            header_parts.append("Using your profile (" + ", ".join(self.profile.summary_parts()) + ").")

        lines = []
        if header_parts:
            lines.append(" ".join(header_parts))
            lines.append("")

        lines.append(f"Here are the top **{len(matches)} AI/STEM scholarship matches**:")
        lines.append("")
        for idx, m in enumerate(matches, start=1):
            s = m.scholarship
            reasons_str = "; ".join(m.reasons)
            lines.append(
                f"{idx}. **{s['name']}** — *{m.match_percent}% match* ({s['funding_type'].title()} funding)\n"
                f"   - **Why it fits**: {reasons_str}\n"
                f"   - **Funding**: {s['funding_details']}\n"
                f"   - **Deadline**: {s['deadline_window']}"
            )
            if m.warnings:
                lines.append(f"   - **Heads-up**: {'; '.join(m.warnings)}")

        # Prompt gently for missing profile details to improve accuracy
        missing = []
        if not self.profile.degree:
            missing.append("degree level (Bachelors/Masters/PhD)")
        if not self.profile.country:
            missing.append("preferred study country")
        if self.profile.gpa is None:
            missing.append("GPA/CGPA")
        if missing:
            lines.append("")
            lines.append(f"Tip: Share your {', '.join(missing)} to refine these rankings further.")

        top_name = matches[0].scholarship["name"] if matches else "Erasmus Mundus"
        return ChatResponse(
            reply="\n".join(lines),
            intent="find_scholarships",
            confidence=confidence,
            profile=self.profile.to_dict(),
            scholarships=serialized,
            suggestions=[
                f"Tell me more about {top_name}",
                "How do I write a strong SOP?",
                "Show application timeline",
            ],
        )
