# PIET 2026-27 Knowledge Base Expansion & Ingest Summary

**Date Verified & Indexed:** 2026-12-03 (`2026-12-02T19:29Z–19:30Z`)  
**Target Index Version:** `data_v3` (`data/versions/data_v3`)  
**Live Symlink State:** `data_live -> data/versions/data_v1` *(not yet switched; awaiting user approval)*

---

## 1. Curated Datasets Created (`piet_dataset/curated_2026_27/`)

Every new record carries `academic_year: "2026-27"`, `is_curated: true` (`1.20x` retrieval boost), `source`, `category`, `course`, `branch`, `semester`, and `last_verified: "2026-12-03"`.

| File | Topic | Records | Primary Verified Official Sources |
| :--- | :--- | ---: | :--- |
| [fees_2026_27.jsonl](file:///home/piet/Documents/dev/pietrag/Piet-Rag/piet_dataset/curated_2026_27/fees_2026_27.jsonl) | Fees & Bus Transport (2026-27) | 97 | `Fee_Structure_26-27_Final.pdf`, `PIET_COLLEGE_FEE_STRUCTURE-06-05-2026.pdf`, `Ph.D._Fee_Structure_2026-26_Odd_Sem..pdf` |
| [hostel_2026_27.jsonl](file:///home/piet/Documents/dev/pietrag/Piet-Rag/piet_dataset/curated_2026_27/hostel_2026_27.jsonl) | Hostel Rooms, Mess, Facilities & Wardens | 11 | `Fee_Structure_26-27_Final.pdf`, `www.piet.co.in/page/hostels-and-dining`, `Hostel_Roles_Responsibilities.pdf` |
| [scholarships_2026_27.jsonl](file:///home/piet/Documents/dev/pietrag/Piet-Rag/piet_dataset/curated_2026_27/scholarships_2026_27.jsonl) | Merit, JEE Main, Sports, Defence, PIET Quest, Ph.D., Medals, Govt/AICTE | 24 | `Fee_Structure_26-27_Final.pdf`, `scholarship-schemes`, `medals-and-scholarships-policy`, `Fellowship_and_Financial_Assistance.pdf`, `AICTE-Pragati-Saksham-Schemes.pdf` |
| [admissions_2026_27.jsonl](file:///home/piet/Documents/dev/pietrag/Piet-Rag/piet_dataset/curated_2026_27/admissions_2026_27.jsonl) | Eligibility, Intake, Counselling Quota, Docs, Refund Policy, Ph.D. Dates, Contacts | 12 | `programmes-offered`, `admission-process`, `Admission_Procedure.pdf`, `reservation-of-seats-and-fee-refund-policy`, `admission.piet.co.in`, `page/ph-d-admission`, `contact` |
| [faculty_2026_27.jsonl](file:///home/piet/Documents/dev/pietrag/Piet-Rag/piet_dataset/curated_2026_27/faculty_2026_27.jsonl) | All Official Faculty Profiles (276) + HOD/Alias Q&As (5) | 281 | `api.piet.co.in/departments/slug/*` (16 departments) + `faculty_personas.json` aliases + 2026-27 timetable teacher-subject legends |
| [timetables_2026_27.jsonl](file:///home/piet/Documents/dev/pietrag/Piet-Rag/piet_dataset/curated_2026_27/timetables_2026_27.jsonl) | 2026-27 Odd/Even Timetables & Academic Calendars | 113 | `Time-Table-10-08-26.pdf` (CSE), `Timetable Odd Sem. (2026-27).pdf` (AI&ML), `CLASSWISE TIMETABLE 2nd/3rd/4th YR` (Cyber), `ECE Odd/Even Sem.pdf`, `Time_Table_July-Dec_2026_Updated.pdf` (MBA), Dept Academic Calendars |
| [syllabus_2026_27.jsonl](file:///home/piet/Documents/dev/pietrag/Piet-Rag/piet_dataset/curated_2026_27/syllabus_2026_27.jsonl) | Subject-by-Subject Syllabi Across UG/PG/Diploma/Ph.D. + Overviews & Q&As | 680 | Autonomous & NEP-2020 PDFs (`Combined BCA/CTIS/AIML (8-8-2026)`, `CSE AI&ML`, `CSE AI&DS`, `MBA`, `BBA NEP/DM/BA`, `Ph.D. CA (13.07.2026)`), `ECE_Scheme_Syllabus.pdf`, `B.Pharm`, `D.Pharm`, `Textile`, `docs_clean_all.jsonl` (`CSE`, `IT`, `Civil`, `Cyber Security`, `BCA DS`, `MCA`, `Diploma ME`) |
| **Total Curated Records** | | **1,218** | |

Raw fetched website pages, REST API JSON dumps, and PDF extracts (`2026-12-03`) are archived under [piet_dataset/raw_2026_27/](file:///home/piet/Documents/dev/pietrag/Piet-Rag/piet_dataset/raw_2026_27).

---

## 2. Index Comparison (`data_v1` / `data_v2` vs `data_v3`)

| Metric | `data_v1` (live) | `data_v2` | `data_v3` (candidate) |
| :--- | ---: | ---: | ---: |
| **Total Chunks** | 19,786 | 19,786 | **21,000** (+1,214) |
| **Reused Embeddings** | — | 19,786 | 19,786 |
| **Newly Embedded (GPU)** | — | 0 | 1,214 *(built in 4.5s on CUDA)* |
| **Embedding Model / Dim** | `BAAI/bge-small-en-v1.5` (384) | `BAAI/bge-small-en-v1.5` (384) | `BAAI/bge-small-en-v1.5` (384) |
| **`markdown`** | 272 | 272 | 272 |
| **`faculty_persona`** | 22 | 22 | **298** (+276) |
| **`external_portal`** | 14 | 14 | 14 |
| **`webpage`** | 4,029 | 4,029 | 4,029 |
| **`document`** | 14,818 | 14,818 | 14,818 |
| **`domain_qa`** | 261 | 261 | **1,199** (+938; 4 exact dupes skipped) |
| **`enriched_qa`** | 23 | 23 | 23 |
| **`synthesized_qa`** | 347 | 347 | 347 |

*(Chunk size `1100`, overlap `180`, `min_alpha_ratio: 0.35`, `skip_pii_biodata: true`, and `excluded_categories: ["student_records"]` were left unchanged; `data_v1` and `data_v2` were untouched.)*

---

## 3. Retrieval Evaluation Gate (`eval/golden.json`)

- **Probes:** 63 total (13 baseline + 50 new English & Hinglish probes covering Fees, Hostel, Scholarships, Syllabus, Timetables, Faculty, Admissions).
- **Initial Run (`run_report_20261202T192906Z.json`):** `60/62 (96.8%)`. Two probes failed and were fixed, plus CSE Core semester-wise syllabus formatting was refined:
  1. Multi-track BCA comparison query (`BCA General, BCA CTIS aur BCA Data Science / AI-ML ki 2026-27 fees kitni hai?`) — top-5 slots were saturated by single-track BCA Data Science Q&As. Added cross-track comparative fee Q&As (`fee_qa_bca_compare`, `fee_qa_bba_compare`, `fee_qa_btech_compare`).
  2. BBA Digital Marketing / Business Analytics syllabus course codes (`B23-UDM`, `B23-UBA`) — fee Q&As outranked raw syllabus chunks. Added curated syllabus Q&As for BBA NEP-2020/DM/BA, ECE/Civil/Textile/B.Pharm, and MCA/Ph.D. CA.
  3. Cleaned pipe-repeated DOCX titles for B.Tech CSE Core (`syllabus_2026_27.jsonl`) and added Sem 1–8 B.Tech CSE Core overview Q&A + probe.
- **Final Run ([run_report_20261202T193554Z.json](file:///home/piet/Documents/dev/pietrag/Piet-Rag/reports/run_report_20261202T193554Z.json)):**
  - **Hit@5:** **`63/63 (100.0%)`** (`passed: true`, threshold `>= 0.90`).

---

## 4. Infrastructure & Security Fixes Applied

- **Docker `data_live` Bind-Mount Bug Fixed ([docker-compose.yml](file:///home/piet/Documents/dev/pietrag/Piet-Rag/docker-compose.yml) & [versioning.py](file:///home/piet/Documents/dev/pietrag/Piet-Rag/src/piet_rag/versioning.py)):**
  - Changed `docker-compose.yml` from bind-mounting `./data_live:/app/data_live:ro` (which dereferenced the host symlink at container start and blocked hot-reloads) to mounting `./data:/app/data:ro` with `PIET_INDEX_DIR=/app/data/live`.
  - Updated `switch_live_symlink` to atomically maintain a relative symlink `data/live -> versions/<ver>` alongside `data_live -> data/versions/<ver>` (currently both point to `data_v1`).
- **Scrubbed [`.env.example`](file:///home/piet/Documents/dev/pietrag/Piet-Rag/.env.example):** Replaced real-looking `CLOUDFLARE_TUNNEL_TOKEN` and `ADMIN_PASSWORD` values with placeholders.

---

## 5. Conflicts & Missing Data Logs

- Conflicts resolved against official 2026-27 sources: [reports/conflicts.md](file:///home/piet/Documents/dev/pietrag/Piet-Rag/reports/conflicts.md)
- Unverified / missing / 404 / scanned items (not guessed): [reports/missing_data.md](file:///home/piet/Documents/dev/pietrag/Piet-Rag/reports/missing_data.md)
