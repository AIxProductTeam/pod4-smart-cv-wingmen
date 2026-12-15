"""Smart CV Wingman — the page only. Logic lives in config.py and services/."""
import streamlit as st

from config import MAX_BULLET_CHARS, ROLE_PACKS, RUBRIC_WEIGHTS
from services.ai_scoring import get_feedback
from services.cv_reader import read_cv
from services.rewriter import check_no_new_facts, pick_weakest, rewrite_bullets
from services.scoring import score_cv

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
    with st.spinner("Scoring your CV..."):
        scoring = score_cv(cv_text, jd_text, role, name)
    safe_text = scoring["safe_text"]
    items = scoring["items"]
    all_bullets = scoring["all_bullets"]
    impact_bullets = scoring["impact_bullets"]

    with st.expander(f"See what we read ({len(all_bullets)} bullets, {len(impact_bullets)} in experience/projects)"):
        st.write("Sections found:", sorted({s for s, _ in items}))
        st.text(cv_text)

    with st.expander("🔒 What the AI sees (personal details hidden)"):
        st.text(safe_text)

    total = scoring["total"]
    st.metric("Overall CV score", f"{total}/100")
    if scoring["areas_missing"]:
        st.caption("Partial score – not included: " + ", ".join(scoring["areas_missing"]))
    st.table([
        {
            "Area": area,
            "Weight": f"{weight}%",
            "Score": f"{scoring['areas'][area]:.1f}/100" if scoring["areas"][area] is not None else "Not scored",
        }
        for area, weight in RUBRIC_WEIGHTS.items()
    ])

    # ---------- Quick checks ----------
    st.subheader("Quick checks")

    length_check = scoring["checks"]["bullet_length"]
    length_score, too_long = length_check["score"], length_check["flagged"]
    st.progress(length_score / 100, text=f"Bullet length: {length_score}/100")
    if too_long:
        with st.expander(f"{len(too_long)} bullets are longer than {MAX_BULLET_CHARS} characters"):
            for b in too_long:
                st.write("• " + b)

    number_check = scoring["checks"]["numbers"]
    number_score, no_number = number_check["score"], number_check["flagged"]
    st.progress(number_score / 100, text=f"Experience & project bullets with numbers: {number_score}/100")
    if no_number:
        with st.expander(f"{len(no_number)} experience/project bullets have no number"):
            for b in no_number:
                st.write("• " + b)

    action_check = scoring["checks"]["action_verbs"]
    action_verb_score, weak_verb_bullets = action_check["score"], action_check["flagged"]
    st.progress(
        action_verb_score / 100,
        text=f"Bullets that start with a strong action verb: {action_verb_score}/100",
    )
    if weak_verb_bullets:
        with st.expander(f"{len(weak_verb_bullets)} bullets do not start with a strong action verb"):
            for b in weak_verb_bullets:
                st.write("• " + b)

    punctuation_check = scoring["checks"]["no_full_stop"]
    punctuation_score, full_stop_bullets = punctuation_check["score"], punctuation_check["flagged"]
    st.progress(
        punctuation_score / 100,
        text=f"Bullets without a full stop at the end: {punctuation_score}/100",
    )
    if full_stop_bullets:
        with st.expander(f"{len(full_stop_bullets)} bullets end with a full stop"):
            for b in full_stop_bullets:
                st.write("• " + b)

    if jd_text.strip():
        if scoring["jd_too_short"]:
            st.info("Paste the full job description (a few lines) to check keyword match.")
        else:
            keyword_check = scoring["checks"]["keyword_alignment"]
            if keyword_check["score"] is None:
                st.info("This job description doesn't list enough specific skills to check. "
                        "Paste the full JD for a keyword match.")
            else:
                keyword_score = keyword_check["score"]
                matched_keywords = keyword_check["matched"]
                missing_keywords = keyword_check["missing"]
                st.progress(
                    keyword_score / 100,
                    text=f"Job description keywords found in your CV: {keyword_score}/100",
                )
                if matched_keywords:
                    st.write("✅ Found: " + ", ".join(matched_keywords))
                if missing_keywords:
                    st.write("❌ Missing: " + ", ".join(missing_keywords))
                if scoring["keyword_method"] == "fallback":
                    st.caption("Keywords estimated without AI (the AI is busy right now). Try again in a minute for a better match.")
                
            dropped_keywords = keyword_check["dropped"]
            if dropped_keywords:
                st.caption(f"Ignored {len(dropped_keywords)} AI-suggested terms that aren't in the job description: "
                           + ", ".join(dropped_keywords))

    # ---------- AI judgement ----------
    st.subheader("AI judgement")
    ai_scores = scoring["ai_scores"]
    if ai_scores is None:
        st.warning("The AI judgement is unavailable right now. Your quick checks are still valid.")
    else:
        st.progress(
            ai_scores.impact_quality.score / 5,
            text=f"Impact quality: {ai_scores.impact_quality.score}/5",
        )
        with st.expander("Impact quality reasons"):
            for reason in ai_scores.impact_quality.reasons:
                st.write(reason)
        st.progress(
            ai_scores.role_fit.score / 5,
            text=f"Role fit: {ai_scores.role_fit.score}/5",
        )
        with st.expander("Role fit reasons"):
            for reason in ai_scores.role_fit.reasons:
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

    st.subheader("Suggested rewrites")
    if st.button("Suggest rewrites for my 3 weakest bullets"):
        weakest_bullets = pick_weakest(
            impact_bullets,
            scoring["checks"]["numbers"]["flagged"],
            scoring["checks"]["action_verbs"]["flagged"],
        )
        if not weakest_bullets:
            st.info("No bullets were flagged for rewriting. Your current CV checks look good.")
        else:
            try:
                with st.spinner("Rewriting your weakest bullets..."):
                    rewrites = rewrite_bullets(weakest_bullets, role, jd_text)
            except Exception:
                st.warning("Gemini couldn't suggest rewrites right now. Your CV checks are still available.")
            else:
                for item in rewrites.items:
                    st.markdown("**Before**")
                    st.write(item.original)
                    if check_no_new_facts(item.original, item.rewrite):
                        st.markdown("**After**")
                        st.write(item.rewrite)
                    else:
                        st.warning("Rewrite rejected: it added a number that wasn't in your CV")
