"""Code-only checks (no AI). Each returns a 0-100 score plus the items to flag. These become agent tools later."""
import re

from config import (
    ACTION_VERB_DATE_RANGE_PATTERN,
    ACTION_VERB_TITLE_PATTERN,
    IMPACT_SECTIONS,
    MAX_BULLET_CHARS,
    STRONG_VERBS,
    WEAK_STARTS,
)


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


def select_action_verb_bullets(items):
    """Pick the bullets the action-verb check looks at: impact sections and PoR, skipping date ranges and project titles."""
    return [
        b for s, b in items
        if (any(k in s for k in IMPACT_SECTIONS) or s == "por")
        and not ACTION_VERB_DATE_RANGE_PATTERN.match(b.strip())
        and not ACTION_VERB_TITLE_PATTERN.match(b.strip())
    ]


def check_action_verbs(bullets):
    """Score 0-100: share of bullets starting with a strong action verb. Also returns weak bullets."""
    if not bullets:
        return 0, []
    weak_bullets = []
    for bullet in bullets:
        text = re.sub(r"^[^a-z]+", "", bullet.lower())
        first_word = re.match(r"[a-z]+", text)
        if (any(text.startswith(phrase) for phrase in WEAK_STARTS) or
                not first_word or
                (first_word.group() not in STRONG_VERBS and
                 not (len(first_word.group()) > 4 and first_word.group().endswith("ed")))):
            weak_bullets.append(bullet)
    score = round(100 * (len(bullets) - len(weak_bullets)) / len(bullets))
    return score, weak_bullets


def check_jd_keywords(cv_text, keywords):
    """Score 0-100 for job-description keywords found in the CV; return matched and missing terms."""
    if not keywords:
        return 0, [], []
    cv_lower = cv_text.lower()
    matched = [keyword for keyword in keywords if keyword.lower() in cv_lower]
    missing = [keyword for keyword in keywords if keyword.lower() not in cv_lower]
    score = round(100 * len(matched) / len(keywords))
    return score, matched, missing
