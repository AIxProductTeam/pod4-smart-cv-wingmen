"""Settings for Smart CV Wingman. Change values here, not in the logic."""
import re
from pathlib import Path

# ---------- AI ----------
MODEL = "gemini-3.5-flash-lite"

GEMINI_RETRY_WAITS = (1, 2, 4)   # seconds to wait before each retry of a busy/server error

# ---------- CV template rules ----------
MAX_BULLET_CHARS = 110           # update when Manoraj shares the template rule
ROLL_NO_PATTERN = r"\b\d{2}[A-Z]{2}\d[A-Z0-9]{4}\b"
ROLE_PACKS = ["Consulting", "Product", "Marketing", "Finance", "Operations"]
RUBRIC_WEIGHTS = {
    "Keyword Alignment": 30,
    "Quantified Impact": 30,
    "Role-Fit": 20,
    "Template Compliance": 20,
}


# ---------- Job description keyword check ----------
JD_MIN_WORDS = 5        # below this, don't even ask Gemini
JD_MIN_KEYWORDS = 3     # need at least this many keywords that really appear in the JD to score

# ---------- Action verbs ----------
WEAK_STARTS = (
    "responsible for", "worked on", "part of", "duties included", "tasked with", "participated in",
)
_VERBS_FILE = Path(__file__).parent / "resources" / "power_verbs.txt"
STRONG_VERBS = {
    line.strip().lower()
    for line in _VERBS_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
}

# ---------- Reading the CV ----------
BULLET_MARKS = "•●▪■◦-–*·"
ALL_SECTIONS = [
    "academic qualification", "work experience", "projects", "internship",
    "positions of responsibility", "awards", "accomplishments",
]
IMPACT_SECTIONS = [
    "work experience", "projects", "internship", "positions of responsibility",
    "awards", "accomplishments", "por",
]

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

# ---------- Career Wingman agent ----------
AGENT_TARGET_SCORE = 75     # the agent stops as soon as the CV reaches this score
AGENT_MAX_ROUNDS = 4        # a round = one rewrite_bullets call (rewrite, then re-score)
AGENT_MIN_GAIN = 2          # a round that adds less than this many points = "no progress", so stop
AGENT_MAX_TOOL_CALLS = 20   # hard budget on tool calls per run (protects the free Gemini quota)
AGENT_MAX_QUESTIONS = 2     # most questions the agent may ask the student in one run
AGENT_PATIENCE = 2          # stop after this many low-gain rounds in a row (one weak round can be noise)
