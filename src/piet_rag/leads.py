"""Student inquiry/lead extraction, SQLite persistence, and atomic Excel (.xlsx) export."""

from __future__ import annotations

import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?(?:91|977)[-\s.]?)?([6-9]\d{9}|9[678]\d{8})(?!\d)")
_NAME_RE = re.compile(
    r"(?:my\s+name\s+is|i\s+am|i'm|mera\s+naam|name\s*[:=-])\s*([A-Za-z][A-Za-z.\s]{1,40}?)(?=\s*(?:,|;|\band\b|\bfrom\b|\bphone\b|\bmob|\bemail\b|\bmail\b|\bnumber\b|\bno\b|\bfor\b|\binterested\b|\bcontact\b|\d|$))",
    re.IGNORECASE,
)
_CITY_RE = re.compile(
    r"(?:from\s+city|city\s*[:=-]|live\s+in|belong\s+to|i\s+am\s+from|from)\s+([A-Za-z][A-Za-z\s]{1,30}?)(?=\s*(?:,|;|\band\b|\bfor\b|\binterested\b|\bphone\b|\bemail\b|\d|$))",
    re.IGNORECASE,
)

# Official PIET helplines / domains that must NEVER be captured as student leads.
_INSTITUTE_PHONES = {"1800120688", "01802569799", "01802569700", "9069547000", "9991177667", "9069664444"}
_NAME_STOPWORDS = {
    "interested",
    "asking",
    "looking",
    "student",
    "from",
    "here",
    "a",
    "an",
    "the",
    "btech",
    "mba",
    "mca",
    "bca",
    "bba",
}
_COURSE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bb\.?\s*tech\b[^,.]{0,25}\b(?:ai\s*[&/\-]?\s*ml|aiml)\b", re.I), "B.Tech CSE (AI & ML)"),
    (re.compile(r"\bb\.?\s*tech\b[^,.]{0,25}\b(?:ai\s*[&/\-]?\s*ds|aids)\b", re.I), "B.Tech CSE (AI & DS)"),
    (re.compile(r"\bb\.?\s*tech\b[^,.]{0,25}\bcyber", re.I), "B.Tech CSE (Cyber Security)"),
    (re.compile(r"\bb\.?\s*tech\b[^,.]{0,20}\bcse\b", re.I), "B.Tech CSE"),
    (re.compile(r"\bb\.?\s*tech\b[^,.]{0,20}\bece\b", re.I), "B.Tech ECE"),
    (re.compile(r"\bb\.?\s*tech\b[^,.]{0,20}\b(?:mech|mechanical)\b", re.I), "B.Tech Mechanical"),
    (re.compile(r"\bb\.?\s*tech\b[^,.]{0,20}\bcivil\b", re.I), "B.Tech Civil"),
    (re.compile(r"\bb\.?\s*tech\b[^,.]{0,20}\btextile\b", re.I), "B.Tech Textile"),
    (re.compile(r"\bb\.?\s*tech\b[^,.]{0,20}\bit\b", re.I), "B.Tech IT"),
    (re.compile(r"\bb\.?\s*tech\b", re.I), "B.Tech"),
    (re.compile(r"\bm\.?\s*tech\b", re.I), "M.Tech"),
    (re.compile(r"\bmba\b", re.I), "MBA"),
    (re.compile(r"\bmca\b", re.I), "MCA"),
    (re.compile(r"\bbca\b[^,.]{0,20}\bctis\b", re.I), "BCA (CTIS)"),
    (re.compile(r"\bbca\b[^,.]{0,20}\b(?:ai|aiml|ds|data\s*science)\b", re.I), "BCA (DS / AI & ML)"),
    (re.compile(r"\bbca\b", re.I), "BCA"),
    (re.compile(r"\bbba\b[^,.]{0,25}\bdigital\s*marketing\b", re.I), "BBA (Digital Marketing)"),
    (re.compile(r"\bbba\b[^,.]{0,25}\bbusiness\s*analytics\b", re.I), "BBA (Business Analytics)"),
    (re.compile(r"\bbba\b", re.I), "BBA"),
    (re.compile(r"\bb\.?\s*pharm\b", re.I), "B.Pharm"),
    (re.compile(r"\bd\.?\s*pharm\b", re.I), "D.Pharm"),
    (re.compile(r"\bdiploma\b", re.I), "Diploma ME"),
    (re.compile(r"\bph\.?\s*d\b", re.I), "Ph.D."),
]


def _normalize_phone(raw: str) -> str:
    digits = re.sub(r"\D", "", raw or "")
    if len(digits) > 10 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) > 10 and digits.startswith("977"):
        return f"+{digits}"
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits


def _safe_cell_text(val: str) -> str:
    s = (val or "").strip()
    if s and s[0] in ("=", "+", "-", "@"):
        # Preserve leading '+' only for phone numbers handled separately; escape formula triggers
        return "'" + s
    return s


def detect_course(text: str) -> str:
    """Detect mentioned PIET course/branch from query or history text."""
    for pat, label in _COURSE_PATTERNS:
        if pat.search(text or ""):
            return label
    return ""


def _extract_unlabeled_name_and_city(text: str, phone: str, email: str) -> tuple[str, str]:
    """Handle comma/newline replies like 'Rahul Sharma, 9876543210, rahul@gmail.com, Panipat'."""
    name = ""
    city = ""
    parts = [p.strip(" .-") for p in re.split(r"[,;\n]+", text) if p.strip()]
    for idx, part in enumerate(parts):
        if "@" in part or _PHONE_RE.search(part) or re.fullmatch(r"[\d+\s-]+", part):
            continue
        if detect_course(part):
            continue
        low = part.lower()
        if any(w in low for w in ("hello", "hi", "admission", "please", "thank", "call", "fees", "hostel", "syllabus", "?")):
            continue
        words = [w for w in part.split() if w.lower() not in _NAME_STOPWORDS]
        if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-z.]+$", w) for w in words):
            cleaned = " ".join(words).title()
            if idx == 0 and not name:
                name = cleaned
            elif len(words) <= 2 and not city and idx >= len(parts) - 2:
                city = cleaned
    return name, city


def extract_student_details(
    text: str, history_texts: list[str] | None = None
) -> dict[str, str] | None:
    """Extract student contact & interest fields when user shares phone or personal email in chat."""
    if not text or len(text) > 2000:
        return None

    phone = ""
    for m in _PHONE_RE.finditer(text):
        norm = _normalize_phone(m.group(0))
        if norm and norm not in _INSTITUTE_PHONES and norm[-10:] not in _INSTITUTE_PHONES:
            phone = norm
            break

    email = ""
    for m in _EMAIL_RE.finditer(text):
        cand = m.group(1).lower()
        if not cand.endswith("@piet.co.in") and not cand.endswith(".piet.co.in"):
            email = cand
            break

    if not phone and not email:
        return None

    name = ""
    m_name = _NAME_RE.search(text)
    if m_name:
        cand = re.sub(r"\s+", " ", m_name.group(1)).strip(" .-")
        words = [w for w in cand.split() if w.lower() not in _NAME_STOPWORDS]
        if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-z.]+$", w) for w in words):
            name = " ".join(words).title()

    city = ""
    m_city = _CITY_RE.search(text)
    if m_city:
        cand_city = re.sub(r"\s+", " ", m_city.group(1)).strip(" .-")
        if 2 <= len(cand_city) <= 28 and cand_city.lower() not in {"piet", "college", "website", "pdf"}:
            city = cand_city.title()

    if not name or not city:
        u_name, u_city = _extract_unlabeled_name_and_city(text, phone, email)
        name = name or u_name
        city = city or u_city

    course = detect_course(text)
    if not course and history_texts:
        for htxt in reversed(history_texts):
            course = detect_course(htxt)
            if course:
                break

    return {
        "name": name,
        "phone": phone,
        "email": email,
        "course": course,
        "city": city,
    }


class StudentLeadStore:
    """Thread-safe SQLite store synchronized atomically to an Excel (.xlsx) workbook."""

    HEADERS = [
        "ID",
        "Timestamp (UTC)",
        "Name",
        "Phone",
        "Email",
        "Course / Branch",
        "City",
        "Source",
        "Query / Notes",
    ]

    def __init__(self, db_path: Path, xlsx_path: Path | None = None) -> None:
        self.db_path = db_path
        self.xlsx_path = xlsx_path or (db_path.parent / "student_leads.xlsx")
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS student_leads (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        name TEXT NOT NULL DEFAULT '',
                        phone TEXT NOT NULL DEFAULT '',
                        email TEXT NOT NULL DEFAULT '',
                        course TEXT NOT NULL DEFAULT '',
                        city TEXT NOT NULL DEFAULT '',
                        source TEXT NOT NULL DEFAULT 'chat_form',
                        query TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_leads_phone ON student_leads(phone)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_leads_email ON student_leads(email)")
                conn.commit()
            finally:
                conn.close()
            if not self.xlsx_path.exists():
                self._export_xlsx_locked()

    def _export_xlsx_locked(self) -> None:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT id, timestamp, name, phone, email, course, city, source, query
                FROM student_leads
                ORDER BY id ASC
                """
            ).fetchall()
        finally:
            conn.close()

        wb = Workbook()
        ws = wb.active
        ws.title = "Student Leads"
        ws.freeze_panes = "A2"

        header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")

        ws.append(self.HEADERS)
        for col_idx in range(1, len(self.HEADERS) + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="left", vertical="center")

        for r in rows:
            ws.append(
                [
                    int(r["id"]),
                    r["timestamp"],
                    _safe_cell_text(r["name"]),
                    str(r["phone"] or ""),
                    _safe_cell_text(r["email"]),
                    _safe_cell_text(r["course"]),
                    _safe_cell_text(r["city"]),
                    _safe_cell_text(r["source"]),
                    _safe_cell_text(r["query"]),
                ]
            )
            phone_cell = ws.cell(row=ws.max_row, column=4)
            phone_cell.number_format = "@"

        widths = [6, 26, 22, 16, 28, 24, 16, 12, 48]
        for idx, width in enumerate(widths, start=1):
            col_letter = chr(64 + idx)
            ws.column_dimensions[col_letter].width = width

        self.xlsx_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.xlsx_path.with_name(f".{self.xlsx_path.name}.tmp")
        wb.save(tmp_path)
        os.replace(tmp_path, self.xlsx_path)

    def upsert(
        self,
        *,
        name: str = "",
        phone: str = "",
        email: str = "",
        course: str = "",
        city: str = "",
        source: str = "chat_form",
        query: str = "",
        timestamp: str | None = None,
    ) -> int:
        """Insert or merge a student lead by phone/email and atomically rewrite Excel sheet."""
        norm_phone = _normalize_phone(phone) if phone else ""
        norm_email = email.strip().lower()
        clean_name = re.sub(r"\s+", " ", name or "").strip()[:100]
        clean_course = re.sub(r"\s+", " ", course or "").strip()[:100]
        clean_city = re.sub(r"\s+", " ", city or "").strip()[:80]
        clean_query = re.sub(r"\s+", " ", query or "").strip()[:500]
        ts = timestamp or datetime.now(timezone.utc).isoformat()

        with self._lock:
            conn = self._connect()
            try:
                existing = None
                if norm_phone:
                    existing = conn.execute(
                        "SELECT * FROM student_leads WHERE phone = ? ORDER BY id DESC LIMIT 1",
                        (norm_phone,),
                    ).fetchone()
                if existing is None and norm_email:
                    existing = conn.execute(
                        "SELECT * FROM student_leads WHERE email = ? ORDER BY id DESC LIMIT 1",
                        (norm_email,),
                    ).fetchone()

                if existing is not None:
                    row_id = int(existing["id"])
                    conn.execute(
                        """
                        UPDATE student_leads
                        SET timestamp = ?,
                            name = ?,
                            phone = ?,
                            email = ?,
                            course = ?,
                            city = ?,
                            source = ?,
                            query = ?
                        WHERE id = ?
                        """,
                        (
                            ts,
                            clean_name or existing["name"],
                            norm_phone or existing["phone"],
                            norm_email or existing["email"],
                            clean_course or existing["course"],
                            clean_city or existing["city"],
                            source if source == "chat_form" else existing["source"],
                            clean_query or existing["query"],
                            row_id,
                        ),
                    )
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO student_leads (timestamp, name, phone, email, course, city, source, query)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (ts, clean_name, norm_phone, norm_email, clean_course, clean_city, source, clean_query),
                    )
                    row_id = int(cur.lastrowid)
                conn.commit()
            finally:
                conn.close()
            self._export_xlsx_locked()
            return row_id

    def count(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                return int(conn.execute("SELECT COUNT(*) FROM student_leads").fetchone()[0])
            finally:
                conn.close()

    def list_recent(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, name, phone, email, course, city, source, query
                    FROM student_leads
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def ensure_xlsx(self) -> Path:
        with self._lock:
            if not self.xlsx_path.exists():
                self._export_xlsx_locked()
            return self.xlsx_path
