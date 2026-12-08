"""Hiding personal details before anything is sent to the AI."""
import re

from config import ROLL_NO_PATTERN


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
