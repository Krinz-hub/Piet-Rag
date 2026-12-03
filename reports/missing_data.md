# Missing / Outdated / Unreachable Data Log — 2026-27 Verification

**Last Verified:** 2026-12-03  
**Rule Applied:** No missing numbers, dates, emails, or schedules were guessed. Every gap verified against `www.piet.co.in`, `api.piet.co.in`, `admission.piet.co.in`, and repo PDFs is recorded below.

## 1. Fee Structure Gaps
- **Detailed Component Split (Exam Fee / Development Fee / Student Fund per UG/PG Course):** `Fee Structure 26-27 Final.pdf` and `PIET COLLEGE FEE STRUCTURE-06-05-2026.pdf` publish **Total Annual Fee**, **Tuition Fee (Annual)**, **Payable in 1st Sem**, and **Payable in Nov/Dec**, but do not break out university/autonomous examination fee vs. development/student fund individually for B.Tech/MBA/MCA/BBA/BCA/Pharmacy/Diploma. *(Only `Ph.D. Fee Structure 2026-27 Odd Sem` itemizes Tuition ₹70,000 + Development ₹12,000 + Library/Internet ₹8,000 = ₹90,000/year, plus one-time Registration ₹5,000 and Thesis Evaluation ₹25,000.)*
- **B.Voc (BFSI) 2026-27 Fee:** Listed as an admission option on `admission.piet.co.in` and `admission-process`, but absent from `Fee Structure 26-27 Final.pdf`.

## 2. Hostel Gaps
- **Detailed Mess Menu, Curfew/Gate Timings & Student Hostel Rulebook PDF:** `www.piet.co.in/page/hostels-and-dining` lists hostel capacity (250 boys, 100 girls), facilities (mess dining, RO water, geysers, AC/coolers, laundry, Wi-Fi, 24x7 guards/CCTV, power backup, midnight food stall), and `Roles-and-Responsibilities-of-officers-and-officials-of-Hostel.pdf` lists wardens and mess committee officers, but no weekly mess menu or student hostel curfew/discipline rulebook PDF is published on `piet.co.in`.

## 3. Scholarship Gaps
- **2026-27 External / State / Government Scholarship Deadlines & Amounts:** PIET hosts `AICTE-Pragati-Saksham-Schemes.pdf` (which lists older ₹30,000/yr Pragati features), while 2026–27 National Scholarship Portal (NSP) and Haryana State Post-Matric (SC/BC/EWS) application deadlines and updated portal amounts are not published on `piet.co.in` (students must check `scholarships.gov.in` / `harchhatravratti.highereduhry.ac.in`).
- **Exact 2026-27 Application Deadlines for PIET Quest & P-KAT:** `scholarship-schemes` describes the 3-round PIET Quest quiz and P-KAT / Super-30 scheme without 2026–27 test dates.

## 4. Syllabus Gaps (Per Course / Branch)
- **M.Tech (CSE):** No scheme or syllabus PDF is published on `piet.co.in/program/m-tech-cse` or department pages.
- **B.Tech Mechanical Engineering (3rd–8th Sem):** No syllabus PDF is published on `piet.co.in/department/mechanical-engineering` (only 2026–27 Odd Sem Academic Calendar and 2024 Odd Sem Timetable exist; Nov/Dec 2026 KUK exam codes appear in the datesheet).
- **Ph.D. Coursework (Management Studies & CSE):** Only Ph.D. Computer Applications coursework (`13.07.2026`, `w.e.f. 2025-26`) is published; Ph.D. Management and Ph.D. CSE coursework syllabi are missing.
- **Broken (HTTP 404) Syllabus Links on Live Website:**
  - `https://api.piet.co.in/uploads/media/1793342448047-Combined%20MCA%20autonomus%20Scheme%20and%201st%20and%202nd%20year%20Syllabus%20(4-12-25).pdf` returned HTTP `404` *(mitigated: individual MCA Autonomous Sem 1–4 PDFs exist in `docs_clean_all.jsonl`)*.
  - `https://api.piet.co.in/uploads/media/1793342448040-Combined%20BCA%20DS%20autonomous%20Scheme%20and%201st-%203rd%20year%20Syllabus%20(8-8-26)%20-%20with%20Self%20Learning.pdf` returned HTTP `404` *(mitigated: BCA-DS Autonomous Sem 1–4 PDFs exist in `docs_clean_all.jsonl`; Sem 5–6 remain missing)*.
- **Outdated / Pre-Autonomous Syllabi on Site:**
  - `B.Tech CSE (Core)` 3rd–8th sem, `B.Tech IT` 3rd–8th sem, `B.Tech Civil`, `B.Tech Textile`, `B.Pharm`, `D.Pharm`, and `Diploma ME` (`sssss.pdf` / 2018–19 1st-year) on the site predate 2026–27 (marked with their exact `w.e.f.` / source dates in metadata).
  - `2.-BBA-Updated-Scheme-2024-25-Autonomous.doc` is a legacy binary `.doc` file (BBA NEP-2020, BBA Digital Marketing, and BBA Business Analytics PDFs are readable and indexed).

## 5. Timetable Gaps (2026-27 Session)
- **Published for 2026–27 (Odd Sem):** B.Tech CSE (3rd/5th/7th), B.Tech CSE AI&ML (3rd/5th/7th), B.Tech CSE Cyber Security (3rd/5th/7th), B.Tech ECE (3rd/5th/7th + Feb–Jun 2026 Even Sem), and MBA (1st/3rd).
- **Missing 2026–27 Class Timetables** *(only 2024–25 PDFs or none posted; live schedules are inside the private Student ERP)*:
  - B.Tech 1st Year (ASH), B.Tech CSE (AI & DS), B.Tech IT, B.Tech Civil, B.Tech Mechanical, B.Tech Textile
  - M.Tech (CSE), MCA, BBA (all tracks), BCA (all tracks), B.Pharm, D.Pharm, Diploma in ME.

## 6. Faculty Directory Gaps
- **Diploma in ME (`department/diploma-in-me`):** Department page has 0 faculty entries listed (website page returns empty tabs; mechanical faculty handle ME subjects).
- **Subjects Taught Mapping:** Public faculty directory tables (`api.piet.co.in`) list `Area of Interest` rather than `Subjects Taught`. Explicit `Subjects Taught` for 2026–27 are verified ONLY for departments whose 2026–27 timetables include teacher-to-subject legends (**CSE, CSE AI&ML, CSE Cyber Security, ECE, MBA**); for all other faculty, `subjects_taught` is omitted or explicitly noted as not publicly listed outside ERP.

## 7. Admission Desk Gaps
- **2026-27 HSTES / Counselling Key Dates & Cutoff Ranks:** `www.piet.co.in/admission-process` contains reservation percentages, eligibility, and required documents, but references older 2021–22 counseling URLs/dates (`techadmissionshry.gov.in` / `onlinetesthry.nic.in`) and does not publish 2026–27 HSTES round dates or JEE Main cutoff ranks. *(Exact 2026–27 admission dates ARE published for **Ph.D.** on `page/ph-d-admission`: 21-09-2026 to 30-04-2027.)*
- **Non-Refundable Registration Receipt Note vs. Policy:** `admission-process` notes `Registration Fee Receipt (₹1000/-)` and `admission.piet.co.in` notes Application Form Fee is non-refundable, while `reservation-of-seats-and-fee-refund-policy` specifies AICTE refund rules with a cut-off note referencing August 10 (no 2026–27 specific withdrawal calendar published).
- **Unreadable Scanned Notices (`20-11-2026`):** `1795188145944-notice 20-11-26.pdf` and `1795188145955-notice regarding reappear examination 20-11-26.pdf` are image-only scanned PDFs with no embedded text layer and no OCR (`tesseract`) installed on host.
