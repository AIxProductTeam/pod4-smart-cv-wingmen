"""Smart CV Wingman — the page only. Logic lives in config.py and services/."""
import streamlit as st

from config import IMPACT_SECTIONS, JD_MIN_KEYWORDS, JD_MIN_WORDS, MAX_BULLET_CHARS, ROLE_PACKS
from services.ai_scoring import extract_jd_keywords, get_feedback, llm_score
from services.checks import (
    check_action_verbs,
    check_bullet_length,
    check_jd_keywords,
    check_no_full_stop,
    check_numbers,
    select_action_verb_bullets,
    ground_keywords,
    fallback_keywords,
)
from services.cv_reader import parse_cv, read_cv
from services.privacy import redact

st.set_page_config(page_title="Smart CV Wingman", page_icon="📄")
st.title("Smart CV Wingman")
st.caption("AIxProduct @VGSoM · Pod 4")

# ---------- Inputs ----------
cv_file = st.file_uploader("Upload your CV", type=["pdf", "docx"])
name = st.text_input("Your full name (optional – we hide it before the AI sees your CV)")
role = st.selectbox("Target role", ROLE_PACKS)
pasted_jd_text = st.text_area(
    "Paste the job description",
    height=150,
    key="jd_text_input",
    disabled=bool(st.session_state.get("jd_file_input")),
    help="Paste a job description or upload a PDF/DOCX below; only one can be active.",
)
jd_file = st.file_uploader(
    "Or upload the job description (PDF or DOCX)",
    type=["pdf", "docx"],
    key="jd_file_input",
    disabled=bool(st.session_state.get("jd_text_input")),
)
jd_text = read_cv(jd_file) if jd_file else pasted_jd_text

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

    # ---------- Quick checks ----------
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

    action_verb_bullets = select_action_verb_bullets(items)
    action_verb_score, weak_verb_bullets = check_action_verbs(action_verb_bullets)
    st.progress(
        action_verb_score / 100,
        text=f"Bullets that start with a strong action verb: {action_verb_score}/100",
    )
    if weak_verb_bullets:
        with st.expander(f"{len(weak_verb_bullets)} bullets do not start with a strong action verb"):
            for b in weak_verb_bullets:
                st.write("• " + b)

    punctuation_score, full_stop_bullets = check_no_full_stop(all_bullets)
    st.progress(
        punctuation_score / 100,
        text=f"Bullets without a full stop at the end: {punctuation_score}/100",
    )
    if full_stop_bullets:
        with st.expander(f"{len(full_stop_bullets)} bullets end with a full stop"):
            for b in full_stop_bullets:
                st.write("• " + b)

    if jd_text.strip():
        if len(jd_text.split()) < JD_MIN_WORDS:
            st.info("Paste the full job description (a few lines) to check keyword match.")
        else:
            try:
                with st.spinner("Finding the key skills in the job description..."):
                    suggested_keywords = extract_jd_keywords(jd_text)
                keyword_method = "gemini"
            except Exception:
                suggested_keywords = fallback_keywords(jd_text)
                keyword_method = "fallback"
            jd_keywords, dropped_keywords = ground_keywords(suggested_keywords, jd_text)
            if len(jd_keywords) < JD_MIN_KEYWORDS:
                st.info("This job description doesn't list enough specific skills to check. "
                        "Paste the full JD for a keyword match.")
            else:
                keyword_score, matched_keywords, missing_keywords = check_jd_keywords(cv_text, jd_keywords)
                st.progress(
                    keyword_score / 100,
                    text=f"Job description keywords found in your CV: {keyword_score}/100",
                )
                if matched_keywords:
                    st.write("✅ Found: " + ", ".join(matched_keywords))
                if missing_keywords:
                    st.write("❌ Missing: " + ", ".join(missing_keywords))
                if keyword_method == "fallback":
                    st.caption("Keywords estimated without AI (the AI is busy right now). Try again in a minute for a better match.")
                
            if dropped_keywords:
                st.caption(f"Ignored {len(dropped_keywords)} AI-suggested terms that aren't in the job description: "
                           + ", ".join(dropped_keywords))

    # ---------- AI judgement ----------
    st.subheader("AI judgement")
    try:
        with st.spinner("Scoring your CV..."):
            scores = llm_score(safe_text, jd_text, role)
    except Exception:
        st.warning("The AI judgement is unavailable right now. Your quick checks are still valid.")
    else:
        st.progress(scores.impact_quality.score / 5, text=f"Impact quality: {scores.impact_quality.score}/5")
        with st.expander("Impact quality reasons"):
            for reason in scores.impact_quality.reasons:
                st.write(reason)
        st.progress(scores.role_fit.score / 5, text=f"Role fit: {scores.role_fit.score}/5")
        with st.expander("Role fit reasons"):
            for reason in scores.role_fit.reasons:
                st.write(reason)

    # ---------- AI feedback ----------
    st.subheader("AI feedback")
    if st.button("Get quick feedback"):
        try:
            with st.spinner("Reading your CV..."):
                feedback = get_feedback(safe_text, jd_text, role)
            st.write(feedback)
        except Exception:
            st.warning("The AI reviewer is busy right now. Your quick checks above are still valid. "
                       "Please try again in a minute.")
