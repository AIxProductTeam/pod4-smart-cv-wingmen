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


def check_no_full_stop(bullets):
    """Score 0-100: share of bullets that do not end with a full stop. Also returns those that do."""
    if not bullets:
        return 0, []
    with_full_stop = [b for b in bullets if b.rstrip().endswith(".")]
    score = round(100 * (len(bullets) - len(with_full_stop)) / len(bullets))
    return score, with_full_stop


def select_action_verb_bullets(items):
    """Pick impact-section bullets except awards/accomplishments, date ranges, and project titles."""
    return [
        b for s, b in items
        if (any(k in s for k in IMPACT_SECTIONS) or s == "por")
        and not any(k in s for k in ("award", "accomplishment"))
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

def _normalise(text):
    """Lowercase and treat hyphens, slashes and extra spaces the same, so 'problem-solving' matches 'problem solving'."""
    return " ".join(re.sub(r"[-/]", " ", text.lower()).split())

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on",
    "or", "our", "the", "this", "to", "we", "will", "with", "you", "your", "role", "job", "candidate",
    "candidates", "work", "team", "should", "must", "have", "has", "who", "able", "ability", "strong",
    "good", "excellent", "experience", "skills", "skill", "required", "preferred", "looking", "including",
    "etc", "such", "using", "use", "per", "across", "into", "their", "they", "them", "that", "these",
    "hiring", "need", "needed", "needs", "support", "help", "build", "join", "about",
    "also", "can", "all", "any", "new", "would", "make", "within", "both", "well",
}


def fallback_keywords(jd_text, limit=15):
    """Pick likely keywords from the job description without AI (used when Gemini is unavailable)."""
    picked, seen = [], set()

    def add(phrase):
        if len(phrase) > 1 and phrase.lower() not in seen:
            seen.add(phrase.lower())
            picked.append(phrase)

    # 1) Short list items, e.g. "Excel, SQL, stakeholder management" (kept word-for-word)
    for chunk in re.split(r"[,;:\n•·|()]|\band\b|\bor\b|\.\s", jd_text, flags=re.IGNORECASE):
        words = re.findall(r"[A-Za-z][A-Za-z+#.\-]*", chunk)
        while words and words[0].lower() in _STOPWORDS:
            words.pop(0)
        while words and words[-1].lower() in _STOPWORDS:
            words.pop()
        if 1 <= len(words) <= 3:
            add(" ".join(words).strip(".-"))

    # 2) Prose JD: add the most frequent meaningful single words
    if len(picked) < 8:
        counts, order = {}, []
        for w in re.findall(r"[A-Za-z][A-Za-z+#]{2,}", jd_text):
            key = w.lower()
            if key in _STOPWORDS:
                continue
            if key not in counts:
                order.append(w)
            counts[key] = counts.get(key, 0) + 1
        already_in_phrase = {part.lower() for phrase in picked for part in phrase.split()}
        for w in sorted(order, key=lambda word: -counts[word.lower()]):
            if w.lower() not in already_in_phrase:
                add(w)
    return picked[:limit]


def ground_keywords(keywords, jd_text):
    """Keep only keywords that actually appear in the job description text. Returns (kept, dropped)."""
    jd_norm = _normalise(jd_text)
    kept, dropped, seen = [], [], set()
    for keyword in keywords:
        key = _normalise(keyword)
        if not key or key in seen:
            continue
        seen.add(key)
        (kept if key in jd_norm else dropped).append(keyword)
    return kept, dropped


def check_jd_keywords(cv_text, keywords):
    """Score 0-100 for job-description keywords found in the CV; return matched and missing terms."""
    if not keywords:
        return 0, [], []
    cv_lower = cv_text.lower()
    matched = [keyword for keyword in keywords if keyword.lower() in cv_lower]
    missing = [keyword for keyword in keywords if keyword.lower() not in cv_lower]
    score = round(100 * len(matched) / len(keywords))
    return score, matched, missing
