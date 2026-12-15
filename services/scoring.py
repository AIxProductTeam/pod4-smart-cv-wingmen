"""Combine code-based and AI-based CV rubric scores."""

from config import (
    JD_MIN_KEYWORDS,
    JD_MIN_WORDS,
    IMPACT_SECTIONS,
    RUBRIC_WEIGHTS,
)
from services.ai_scoring import extract_jd_keywords, llm_score
from services.checks import (
    check_action_verbs,
    check_bullet_length,
    check_jd_keywords,
    check_no_full_stop,
    check_numbers,
    fallback_keywords,
    ground_keywords,
    select_action_verb_bullets,
)
from services.cv_reader import parse_cv
from services.privacy import redact


def combine_scores(parts):
    """Combine available area scores using rubric weights rescaled to the available areas."""
    areas_used = [area for area in RUBRIC_WEIGHTS if parts.get(area) is not None]
    areas_missing = [area for area in RUBRIC_WEIGHTS if parts.get(area) is None]
    if not areas_used:
        return None, [], areas_missing
    available_weight = sum(RUBRIC_WEIGHTS[area] for area in areas_used)
    weighted_score = sum(parts[area] * RUBRIC_WEIGHTS[area] for area in areas_used)
    return round(weighted_score / available_weight), areas_used, areas_missing


def score_cv(cv_text, jd_text, role, name=""):
    """Run CV checks and scoring, returning check results and combined rubric scores."""
    jd_text = jd_text or ""
    safe_text = redact(cv_text, name)
    items = parse_cv(cv_text)
    all_bullets = [bullet for _, bullet in items]
    impact_bullets = [
        bullet for section, bullet in items
        if any(section_name in section for section_name in IMPACT_SECTIONS)
    ]
    if not impact_bullets:
        impact_bullets = all_bullets

    length_score, too_long = check_bullet_length(all_bullets)
    number_score, no_number = check_numbers(impact_bullets)
    action_bullets = select_action_verb_bullets(items)
    action_score, weak_verb_bullets = check_action_verbs(action_bullets)
    punctuation_score, full_stop_bullets = check_no_full_stop(all_bullets)

    keyword_score = None
    matched_keywords = []
    missing_keywords = []
    dropped_keywords = []
    keyword_method = None
    jd_too_short = bool(jd_text.strip()) and len(jd_text.split()) < JD_MIN_WORDS
    if jd_text.strip() and not jd_too_short:
        try:
            suggested_keywords = extract_jd_keywords(jd_text)
            keyword_method = "gemini"
        except Exception:
            suggested_keywords = fallback_keywords(jd_text)
            keyword_method = "fallback"
        jd_keywords, dropped_keywords = ground_keywords(suggested_keywords, jd_text)
        if len(jd_keywords) >= JD_MIN_KEYWORDS:
            keyword_score, matched_keywords, missing_keywords = check_jd_keywords(cv_text, jd_keywords)

    ai_scores = None
    impact_quality_score = None
    role_fit_score = None
    try:
        ai_scores = llm_score(safe_text, jd_text, role)
        impact_quality_score = ai_scores.impact_quality.score / 5 * 100
        role_fit_score = ai_scores.role_fit.score / 5 * 100
    except Exception:
        ai_scores = None
        impact_quality_score = None
        role_fit_score = None

    if impact_quality_score is None:
        quantified_impact = (number_score * 0.4 + action_score * 0.2) / 0.6
    else:
        quantified_impact = number_score * 0.4 + action_score * 0.2 + impact_quality_score * 0.4

    areas = {
        "Keyword Alignment": keyword_score,
        "Quantified Impact": quantified_impact,
        "Role-Fit": role_fit_score,
        "Template Compliance": (length_score + punctuation_score) / 2,
    }
    total, areas_used, areas_missing = combine_scores(areas)

    return {
        "safe_text": safe_text,
        "items": items,
        "all_bullets": all_bullets,
        "impact_bullets": impact_bullets,
        "checks": {
            "bullet_length": {"score": length_score, "flagged": too_long},
            "numbers": {"score": number_score, "flagged": no_number},
            "action_verbs": {"score": action_score, "flagged": weak_verb_bullets},
            "no_full_stop": {"score": punctuation_score, "flagged": full_stop_bullets},
            "keyword_alignment": {
                "score": keyword_score,
                "matched": matched_keywords,
                "missing": missing_keywords,
                "dropped": dropped_keywords,
            },
        },
        "ai_scores": ai_scores,
        "areas": areas,
        "total": total,
        "areas_used": areas_used,
        "areas_missing": areas_missing,
        "keyword_method": keyword_method,
        "jd_too_short": jd_too_short,
    }
