"""Settings for Smart CV Wingman. Change values here, not in the logic."""
import re
from pathlib import Path

# ---------- AI ----------
MODEL = "gemini-3.5-flash-lite"

# ---------- CV template rules ----------
MAX_BULLET_CHARS = 110           # update when Manoraj shares the template rule
ROLL_NO_PATTERN = r"\b\d{2}[A-Z]{2}\d[A-Z0-9]{4}\b"
ROLE_PACKS = ["Consulting", "Product", "Marketing", "Finance", "Operations"]

# ---------- Action verbs ----------
WEAK_STARTS = (
    "responsible for", "worked on", "helped", "assisted", "involved in",
    "participated in", "handled", "tasked with", "duties included", "part of",
)
_VERBS_FILE = Path(__file__).parent / "resources" / "power_verbs.txt"
STRONG_VERBS = {
    line.strip().lower()
    for line in _VERBS_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
}

# ---------- Reading the CV ----------
BULLET_MARKS = "•●▪■◦-–*·"
IMPACT_SECTIONS = ["experience", "internship", "project", "responsibility", "position"]
ALL_SECTIONS = IMPACT_SECTIONS + ["education", "academic", "achievement", "award",
                                  "extra", "curricular", "skill", "certification", "interest"]

ACTION_VERB_DATE_RANGE_PATTERN = re.compile(
    r"^(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+['’]?\d{2,4}|\d{1,2}[/-]\d{2,4}|\d{4})"
    r"\s*(?:[-–—]|to)\s*"
    r"(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+['’]?\d{2,4}|\d{1,2}[/-]\d{2,4}|\d{4})\b",
    re.IGNORECASE,
)
ACTION_VERB_TITLE_PATTERN = re.compile(
    r"^(?:project\s+(?:title|name)\b|project\s*[:\-]|title\s*[:\-])",
    re.IGNORECASE,
)
