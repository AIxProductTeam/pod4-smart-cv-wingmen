"""Rewrite selected CV bullets while guarding against added numeric facts."""
import re

import streamlit as st
from google.genai import types
from pydantic import BaseModel

from services.gemini_client import generate


class Rewrite(BaseModel):
    original: str
    rewrite: str


class Rewrites(BaseModel):
    items: list[Rewrite]


def pick_weakest(impact_bullets, no_number, weak_verbs, n=3):
    """Pick bullets flagged by both checks first, then either check, preserving source order."""
    no_number_set = set(no_number)
    weak_verbs_set = set(weak_verbs)
    both = [
        bullet for bullet in impact_bullets
        if bullet in no_number_set and bullet in weak_verbs_set
    ]
    either = [
        bullet for bullet in impact_bullets
        if (bullet in no_number_set or bullet in weak_verbs_set)
        and not (bullet in no_number_set and bullet in weak_verbs_set)
    ]
    return (both + either)[:n]


@st.cache_data(show_spinner=False)
def rewrite_bullets(bullets, role, jd_text):
    """Rewrite selected bullets with Gemini, raising when no valid response is returned."""
    if not bullets:
        return Rewrites(items=[])

    system_instruction = f"""Rewrite each bullet for a {role} CV following the VGSoM guidelines:
- Start with a power verb, put the most important word first, show the result, never end with a full stop, and aim to fill one full line (or close to two full lines).
- Use ONLY facts in the original bullet. Never add numbers, tools, skills, companies or results not in it. Keep every original number exactly.
- Where a result needs a missing number, write [add metric].
- Use the job description only to frame relevance, not as a source of facts to add.
- Return each original bullet exactly as given, with one rewrite per bullet in the same order."""
    prompt = "Rewrite only these CV bullets:\n" + "\n".join(
        f"{index}. {bullet}" for index, bullet in enumerate(bullets, start=1)
    )
    if jd_text.strip():
        prompt += "\n\nTarget job description:\n" + jd_text

    reply = generate(
        prompt,
        types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0,
            response_mime_type="application/json",
            response_schema=Rewrites,
        ),
    )
    if reply.parsed is None:
        raise ValueError("Gemini returned no parsed rewrites.")
    if [item.original for item in reply.parsed.items] != bullets:
        raise ValueError("Gemini returned rewrites that do not match the requested bullets.")
    return reply.parsed


_NUMBER_PATTERN = re.compile(r"(?:₹\s*)?[-+]?\d[\d,]*(?:\.\d+)?\s*%?")


def check_no_new_facts(original, rewrite):
    """Return whether a rewrite contains only number tokens already present in its original."""
    original_numbers = {
        re.sub(r"\s+", "", number)
        for number in _NUMBER_PATTERN.findall(original)
    }
    rewrite_numbers = {
        re.sub(r"\s+", "", number)
        for number in _NUMBER_PATTERN.findall(rewrite)
    }
    return rewrite_numbers.issubset(original_numbers)
