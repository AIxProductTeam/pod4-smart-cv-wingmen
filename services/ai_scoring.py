"""Everything that asks Gemini for a judgement: prompt rules, keyword extraction, feedback."""
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st
from google.genai import types

from services.gemini_client import generate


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


@st.cache_data(show_spinner=False)
def extract_jd_keywords(jd_text):
    """Extract key job skills and keywords with Gemini."""
    prompt = (
                "Identify the 10 to 15 most important skills, tools, and keywords a CV should show for this job. "
        "Return short 1-3 word phrases taken from the job description.\n"
        "Only include phrases that appear word-for-word in the job description. Do not add skills the "
        "role usually needs if the text doesn't mention them. If the description lists fewer, return fewer.\n\n"
        "Job description:\n" + jd_text
    )
    reply = generate(
        prompt,
        types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=list[str],
        ),
    )
    return reply.parsed or []


def get_feedback(safe_text, jd_text, role):
    """Ask Gemini for 3 grounded tips on the (redacted) CV, optionally against a job description."""
    prompt = "CV:\n" + safe_text
    if jd_text:
        prompt += "\n\nTarget job description:\n" + jd_text
    reply = generate(
        prompt,
        types.GenerateContentConfig(
            system_instruction=reviewer_rules(role),
            temperature=0,
        ),
    )
    return reply.text
