import re
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st
import pdfplumber
from docx import Document
from google import genai
from google.genai import types

st.set_page_config(page_title="Smart CV Wingman", page_icon="📄")
st.title("Smart CV Wingman")
st.caption("AIxProduct @VGSoM · Pod 4")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"      
MAX_BULLET_CHARS = 110           # update when Manoraj shares the template rule
ROLL_NO_PATTERN = r"\b\d{2}[A-Z]{2}\d[A-Z0-9]{4}\b"
ROLE_PACKS = ["Consulting", "Product", "Marketing", "Finance", "Operations"]


# ---------- Reading the CV ----------
BULLET_MARKS = "•●▪■◦-–*·\uf0b7\uf0a7\uf076\uf0d8\uf0fc"
IMPACT_SECTIONS = ["experience", "internship", "project", "responsibility", "position"]
ALL_SECTIONS = IMPACT_SECTIONS + ["education", "academic", "achievement", "award",
                                  "extra", "curricular", "skill", "certification", "interest"]


def redact(cv_text, name=""):
    """Hide personal details from CV text before AI review."""
    lines = cv_text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.strip():
            ending = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else "\r" if line.endswith("\r") else ""
            lines[index] = "[NAME]" + ending
            break
    cv_text = "".join(lines)

    cv_text = re.sub(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[EMAIL]", cv_text, flags=re.IGNORECASE)
    cv_text = re.sub(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)", "[PHONE]", cv_text)
    cv_text = re.sub(
        r"\b(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com)(?:/[^\s<>()\[\]{}]*)?",
        "[LINK]",
        cv_text,
        flags=re.IGNORECASE,
    )
    cv_text = re.sub(ROLL_NO_PATTERN, "[ROLL NO]", cv_text)

    if name.strip():
        name_parts = re.findall(r"[^\W\d_]+", name, flags=re.UNICODE)
        full_name = r"\s+".join(re.escape(part) for part in name.strip().split())
        cv_text = re.sub(rf"(?<!\w){full_name}(?!\w)", "[NAME]", cv_text, flags=re.IGNORECASE)
        for part in name_parts:
            if len(part) > 2:
                cv_text = re.sub(rf"(?<!\w){re.escape(part)}(?!\w)", "[NAME]", cv_text, flags=re.IGNORECASE)

    return cv_text


def read_cv(file):
    """Pull the text out of a PDF or Word CV."""
    if file.name.lower().endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    doc = Document(file)
    return "\n".join(p.text for p in doc.paragraphs)


def section_of(line):
    """If the line is a section heading (e.g. 'WORK EXPERIENCE'), return it in lowercase; otherwise None."""
    clean = line.strip(" :|").lower()
    if len(clean) > 40:
        return None
    return clean if any(name in clean for name in ALL_SECTIONS) else None


def parse_cv(cv_text):
    """Split the CV into (section, bullet) pairs, joining lines that wrapped back into one bullet."""
    items, section, current = [], "other", None
    for raw in cv_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = section_of(line)
        if heading:
            if current:
                items.append((section, current))
                current = None
            section = heading
            continue
        has_marker = line[0] in BULLET_MARKS
        text = line.lstrip(BULLET_MARKS + " ").strip()
        continues = (not has_marker and current is not None and
                     (text[:1].islower() or current.rstrip().endswith((",", "–", "-", "&", "and"))))
        if continues:
            current += " " + text
        else:
            if current:
                items.append((section, current))
            current = text
    if current:
        items.append((section, current))
    return [(s, b) for s, b in items if len(b) >= 25]


# ---------- Code checks (agent tools for Dec 10-14) ----------
def check_bullet_length(bullets, max_chars=MAX_BULLET_CHARS):
    """Score 0-100: share of bullets within the template's length limit. Also returns the long ones."""
    if not bullets:
        return 0, []
    too_long = [b for b in bullets if len(b) > max_chars]
    score = round(100 * (len(bullets) - len(too_long)) / len(bullets))
    return score, too_long


def check_numbers(bullets):
    """Score 0-100: share of bullets that contain a number (digits, %, ₹). Also returns bullets without one."""
    if not bullets:
        return 0, []
    no_number = [b for b in bullets if not re.search(r"\d|%|₹", b)]
    score = round(100 * (len(bullets) - len(no_number)) / len(bullets))
    return score, no_number


def reviewer_rules(role):
        """Fixed rules for the feedback prompt: today's date, no tier labels, grounded tips only."""
        today = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %B %Y")
        return f"""You are a placement reviewer at an Indian B-school, reviewing a student's CV for {role} roles.

Rules:
- Personal details appear as [NAME], [EMAIL] etc. Ignore them.
- Today's date is {today}. Any date on or before today is in the past. Only flag dates
    that contradict each other inside the CV (overlapping roles, or a month count that
    doesn't match its date range).
- Never label, rank or tier schools, colleges or companies (no "Tier-1", "MBB", "top-tier").
    Judge only what the CV says the student did.
- Base every tip on text that is actually in the CV or job description, and quote the
    bullet you are talking about.
- Give exactly 3 tips. For each: the issue, why it matters for {role} roles, and a concrete fix.
- Never invent numbers or facts. If a metric is missing, write [add metric]."""


# ---------- The page ----------
cv_file = st.file_uploader("Upload your CV", type=["pdf", "docx"])
name = st.text_input("Your full name (optional – we hide it before the AI sees your CV)")
role = st.selectbox("Target role", ROLE_PACKS)
jd_text = st.text_area("Paste the job description", height=150)

if cv_file:
    cv_text = read_cv(cv_file)
    safe_text = redact(cv_text, name)
    items = parse_cv(cv_text)
    all_bullets = [b for _, b in items]
    impact_bullets = [b for s, b in items if any(k in s for k in IMPACT_SECTIONS)]
    if not impact_bullets:          # no headings found: fall back to checking everything
        impact_bullets = all_bullets

    with st.expander(f"See what we read ({len(all_bullets)} bullets, {len(impact_bullets)} in experience/projects)"):
        st.write("Sections found:", sorted({s for s, _ in items}))
        st.text(cv_text)

    with st.expander("🔒 What the AI sees (personal details hidden)"):
        st.text(safe_text)

    st.subheader("Quick checks")

    length_score, too_long = check_bullet_length(all_bullets)
    st.progress(length_score / 100, text=f"Bullet length: {length_score}/100")
    if too_long:
        with st.expander(f"{len(too_long)} bullets are longer than {MAX_BULLET_CHARS} characters"):
            for b in too_long:
                st.write("• " + b)

    number_score, no_number = check_numbers(impact_bullets)
    st.progress(number_score / 100, text=f"Experience & project bullets with numbers: {number_score}/100")
    if no_number:
        with st.expander(f"{len(no_number)} experience/project bullets have no number"):
            for b in no_number:
                st.write("• " + b)

    st.subheader("AI feedback")
    if st.button("Get quick feedback"):
        prompt = "CV:\n" + safe_text
        if jd_text:
            prompt += "\n\nTarget job description:\n" + jd_text
        with st.spinner("Reading your CV..."):
            reply = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=reviewer_rules(role),
                    temperature=0,
                ),
            )
        st.write(reply.text)