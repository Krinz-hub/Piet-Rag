"""Lightweight conversational intent classifier for PIET AI chat."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Sequence

from piet_rag.leads import detect_course

IntentKind = Literal["greeting_casual", "lead_submission", "admission_intent", "college_info"]

_GREETING_RE = re.compile(
    r"^(?:"
    r"hi+|hello+|hey+|hlo+|namaste+|hola|good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+you(?:\s+doing)?|kaise\s+ho|kya\s+haal(?:\s+hai)?|sup|yo|"
    r"thanks?(?:\s+you)?(?:\s+so\s+much)?|thank\s+you|dhanyavaad|shukriya|ok(?:ay)?|cool|nice|great|bye+|see\s+ya"
    r")[\s!.,?]*$",
    re.IGNORECASE,
)

_CASUAL_ABOUT_BOT_RE = re.compile(
    r"^(?:what\s+can\s+you\s+do|how\s+can\s+you\s+help|kya\s+kar\s+sakte\s+ho|help\s+me)[\s?!.]*$",
    re.IGNORECASE,
)

_ADMISSION_INTENT_RE = re.compile(
    r"(?:"
    r"\b(?:want|wanting|looking|planning|interested|wish|like|need)\b[^.!?\n]{0,35}\b(?:take\s+admission|admission|admit|enroll|enrol|join|apply)\b"
    r"|\b(?:how\s+(?:to|can\s+i)|steps\s+to|process\s+(?:for|of|to))\b[^.!?\n]{0,35}\b(?:take\s+admission|admission|apply|join|enroll)\b"
    r"|\badmission\s+(?:lena|chahiye|karna|karwana|process|form|criteria|inquiry|enquiry|kaise|kab|open)\b"
    r"|\b(?:mujhe|muze|humko|mereko|i)\b[^.!?\n]{0,35}\badmission\b"
    r"|\b(?:seat\s+(?:booking|available|chahiye|milegi)|counsell?ing|management\s+quota)\b"
    r")",
    re.IGNORECASE,
)

_NON_QUESTION_INFO_RE = re.compile(
    r"(?:what|which|when|where|how\s+much|kitna|kitni|kya|fees?|fee|syllabus|timetable|hostel|scholarship|bus|transport|faculty|hod|who\s+is|\?)",
    re.IGNORECASE,
)

_HINGLISH_MARKERS = re.compile(
    r"\b(?:kaise|kya|haal|mujhe|muze|chahiye|lena|karna|hain|hai|me|se|shukriya|dhanyavaad|batao)\b",
    re.IGNORECASE,
)


@dataclass
class ChatIntent:
    kind: IntentKind
    detected_course: str = ""
    has_question: bool = False


def has_factual_question(text: str) -> bool:
    """Return True if a message with contact details ALSO asks a factual college question."""
    low = (text or "").strip()
    if "?" in low:
        return True
    return bool(
        re.search(
            r"\b(?:what|which|when|where|how\s+much|fees?|tuition|hostel|scholarship|syllabus|timetable|bus|tell\s+me|batao|kitna|kitni)\b",
            low,
            re.IGNORECASE,
        )
    )


def classify_chat_intent(
    query: str,
    history_turns: Sequence[object] = (),
    *,
    has_lead: bool = False,
    lead_already_shared: bool = False,
) -> ChatIntent:
    """Classify user intent cleanly without blocking normal college RAG queries."""
    q = (query or "").strip()
    course = detect_course(q)
    if not course and history_turns:
        for t in reversed(history_turns):
            c = detect_course(getattr(t, "content", "") or "")
            if c:
                course = c
                break

    if has_lead:
        return ChatIntent(
            kind="lead_submission",
            detected_course=course,
            has_question=has_factual_question(q),
        )

    if _GREETING_RE.match(q) or _CASUAL_ABOUT_BOT_RE.match(q):
        return ChatIntent(kind="greeting_casual", detected_course=course)

    if not lead_already_shared and _ADMISSION_INTENT_RE.search(q):
        return ChatIntent(kind="admission_intent", detected_course=course, has_question=True)

    return ChatIntent(kind="college_info", detected_course=course, has_question=bool(_NON_QUESTION_INFO_RE.search(q)))


def build_greeting_reply(query: str) -> str:
    """Friendly response for casual greetings and thanks."""
    q = (query or "").strip().lower()
    is_hi = bool(_HINGLISH_MARKERS.search(q)) or "namaste" in q
    if any(w in q for w in ("thank", "dhanyavaad", "shukriya")):
        return (
            "You're welcome! Let me know if you need anything else about PIET admissions, fees, courses, hostels, or campus life."
            if not is_hi
            else "Swagat hai! Agar aapko PIET admission, fees, hostel, syllabus ya faculty ke baare me kuch aur puchna ho to zaroor batayein."
        )
    if any(w in q for w in ("bye", "see ya")):
        return "Goodbye! Feel free to reach out anytime for help with PIET admissions or campus details."
    if is_hi:
        return (
            "Namaste! Main **PIET AI** hoon. Main aapki PIET (Panipat Institute of Engineering & Technology) ke "
            "**2026–27 Admissions, Fees, Scholarships, Hostel, Bus Routes, Syllabus, Timetables aur Faculty** se judi jankari me madad kar sakta hoon. Aap kya jaanna chahenge?"
        )
    return (
        "Hello! I'm **PIET AI**, the campus assistant for Panipat Institute of Engineering & Technology (PIET). "
        "I can help you with **2026–27 Admissions, Fee Structure, Scholarships, Hostels, Bus Routes, Syllabi, Timetables, and Faculty contacts** — just ask in English or Hinglish!"
    )


def build_lead_confirmation_reply(lead: dict[str, str], is_hinglish: bool = False) -> str:
    """Confirm captured student contact details cleanly without hitting RAG retrieval."""
    parts = []
    if lead.get("name"):
        parts.append(f"**Name:** {lead['name']}")
    if lead.get("phone"):
        parts.append(f"**Phone:** {lead['phone']}")
    if lead.get("email"):
        parts.append(f"**Email:** {lead['email']}")
    if lead.get("course"):
        parts.append(f"**Course / Branch:** {lead['course']}")
    if lead.get("city"):
        parts.append(f"**City:** {lead['city']}")
    summary = " | ".join(parts)

    if is_hinglish:
        return (
            f"Dhanyavaad! Aapki details admission team ke Excel record me save ho gayi hain:\n\n"
            f"- {summary}\n\n"
            f"PIET Admission Desk jald aapse contact karega. Direct apply ya helpline ke liye: "
            f"[admission.piet.co.in](https://admission.piet.co.in/) | Toll-Free: **1800-120-6884** / **+91 9069547000**."
        )
    return (
        f"Thank you! I've saved your admission inquiry details to our Admission Desk Excel sheet:\n\n"
        f"- {summary}\n\n"
        f"Our Admission Team will reach out to you soon. You can also apply directly at "
        f"[admission.piet.co.in](https://admission.piet.co.in/) or call **1800-120-6884** / **+91 9069547000**."
    )
