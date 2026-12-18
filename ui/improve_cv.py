"""The "Improve my CV" section: runs the Career Wingman agent and shows its steps, questions and results.

Use it from app.py with one line, after the score section:
    render_improve_cv(cv_text, jd_text, role, name, current_score=total)
"""
import hashlib

import streamlit as st

from services.agent import new_agent_state, run_agent
from services.cv_report import changes_docx, group_by_section

_KEY = "wingman_run"   # where the current agent run lives in st.session_state


# ---------- Helpers ----------
def _run_id(cv_text, jd_text, role):
    """A new CV, JD or role means a new run, so old answers never mix with a different CV."""
    return hashlib.sha256(f"{cv_text}|{jd_text}|{role}".encode("utf-8")).hexdigest()[:12]


def _short(text, limit=90):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe_step(step):
    """One plain line per agent step, for the live progress box and the step history."""
    tool, result = step["tool"], step["result"]
    if "error" in result:
        return f"⚠️ {tool}: {result['error']}"
    if tool == "score_cv":
        return f"📊 Scored your CV: **{result.get('total')}**/100"
    if tool == "find_weak_bullets":
        return f"🔍 Found {len(result.get('bullets', []))} weak bullets to improve"
    if tool == "ask_student":
        return f"❓ Asked you about {result.get('bullets_asked')} bullets"
    if tool == "rewrite_bullets":
        applied = result.get("applied", [])
        used = sum(a.get("used_student_facts", False) for a in applied)
        rejected = len(result.get("rejected", []))
        line = (f"✍️ Rewrote {len(applied)} bullets{f' ({used} with your numbers)' if used else ''}"
                f"{f', {rejected} not changed' if rejected else ''} "
                f"→ score **{result.get('new_score')}** ({result.get('gain') or 0:+})")
        if result.get("undone"):
            line += " — this made the score worse, so it was undone"
        return line
    if tool == "finish":
        return "✅ Finished"
    return f"• {tool}"


def _changes(state):
    """Every rewrite that is still in the improved CV (rounds that were undone are left out)."""
    changes = []
    for step in state["steps"]:
        result = step["result"]
        if step["tool"] == "rewrite_bullets" and not result.get("undone"):
            changes += result.get("applied", [])
    return changes


def _run(state, answers=None):
    """Run (or resume) the agent with a live progress box, then refresh the page."""
    with st.status("Career Wingman is working on your CV…", expanded=True) as box:
        try:
            run_agent(state, student_answer=answers, on_step=lambda step: box.write(describe_step(step)))
        except Exception as err:   # the agent ends cleanly on its own errors; this is a last safety net
            state["finished"], state["stop_reason"] = True, "error"
            state["pending_question"], state["pending_bullets"] = None, []
            state["summary"] = f"Something went wrong, so I stopped: {type(err).__name__}: {err}"
        if state["pending_question"]:
            box.update(label="Career Wingman has a question for you", state="complete", expanded=False)
        else:
            box.update(label="Career Wingman is done", state="complete", expanded=False)
    st.rerun()


# ---------- Parts of the section ----------
def _start(cv_text, jd_text, role, name, run_id, current_score):
    if current_score >= 100:
        st.success("Your CV already scores 100/100. There's nothing left for the agent to improve.")
        return
    lowest = current_score + 1
    suggested = min(current_score + 15, 100)   # realistic: rewording + your numbers usually add 10-20 points
    if current_score >= 90:
        st.info(f"Your CV already scores {current_score}/100, so the agent will only polish what it can.")
    # No min/max on the box itself: Streamlit would silently keep the last valid number.
    # We check the number ourselves and disable the button while it's out of range.
    target = st.number_input(f"Target score (your CV scores {current_score} now)", value=suggested, step=1,
                             help="The agent stops as soon as your CV reaches this score, or earlier if it can't "
                                  "improve further without inventing facts.")
    valid = lowest <= target <= 100
    if not valid:
        st.error(f"Pick a target between {lowest} and 100 (it must be higher than your current score).")
    if st.button("Improve my CV", type="primary", disabled=not valid):
        state = new_agent_state(cv_text, jd_text, role, name, target=int(target))
        st.session_state[_KEY] = {"id": run_id, "state": state}
        _run(state)


def _questions(state):
    st.markdown(f"**{state['pending_question']}**")
    st.caption("Only real numbers, please: the agent never makes them up. Leave a box empty to skip that bullet.")
    asked = state["questions"]   # makes the boxes new for each round of questions
    with st.form(f"wingman_answers_{asked}"):
        answers = []
        for i, item in enumerate(state["pending_bullets"]):
            st.markdown(f"> {item['bullet']}")
            answers.append(st.text_input(item["question"], key=f"wingman_answer_{asked}_{i}"))
        sent = st.form_submit_button("Continue", type="primary")
    if sent:
        _run(state, answers)


def _result(state):
    start, now = state["score_start"], state["score_now"]
    if start is not None and now is not None:
        left, right = st.columns(2)
        left.metric("Before", f"{start}/100")
        right.metric("After", f"{now}/100", delta=now - start)

    message = state["summary"] or "Done."
    if state["stop_reason"] == "target":
        st.success(message)
    elif state["stop_reason"] == "error":
        st.error(message)
    else:
        st.info(message)

    for item in state.get("unused_answers", []):
        st.warning(f"Your answer \"{item['answer']}\" wasn't used for \"{_short(item['bullet'], 70)}\": "
                   f"{item['reason']}. You can add it to that bullet yourself.")

    changes = _changes(state)
    if changes:
        grouped = group_by_section(state["original_cv_text"], changes)
        st.markdown("**Changes to make in your CV**")
        st.caption("Replace each old bullet with the new one in your VGSoM template. "
                   "Use the copy icon on the new bullet.")
        for section, items in grouped.items():
            st.markdown(f"**{section}**")
            for change in items:
                mark = " · used your numbers" if change.get("used_student_facts") else ""
                st.caption(f"Replace: ~~{change['before']}~~{mark}")
                st.code(change["after"], language=None, wrap_lines=True)
        st.download_button(
            "Download these changes (Word)",
            changes_docx(grouped, state.get("still_to_fix", []), state["score_start"], state["score_now"], state["role"]),
            file_name="cv_changes.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    elif state["stop_reason"] != "error":
        st.info("No bullet needed rewriting: they already have numbers and strong action verbs.")

    if state.get("still_to_fix"):
        st.markdown("**Still worth improving** (add real numbers if you have them)")
        for bullet in state["still_to_fix"]:
            st.markdown(f"- {bullet}")


def _history(state):
    if state["steps"]:
        with st.expander("What the agent did, step by step"):
            for step in state["steps"]:
                st.markdown(describe_step(step))


# ---------- The section ----------
def render_improve_cv(cv_text, jd_text, role, name="", current_score=0):
    """The whole "Improve my CV" section. Call it once the CV has been scored, with that score."""
    st.subheader("Improve my CV with Career Wingman")
    st.caption("An AI agent finds your weakest bullets, asks you for missing numbers, rewrites them to "
               "VGSoM guidelines and re-scores your CV. It never invents facts, and your original CV is not changed.")

    run_id = _run_id(cv_text, jd_text, role)
    saved = st.session_state.get(_KEY)
    if not saved or saved["id"] != run_id:   # no run yet, or the CV/JD/role changed
        _start(cv_text, jd_text, role, name, run_id, int(current_score or 0))
        return

    state = saved["state"]
    _history(state)
    if state["finished"]:
        _result(state)
    elif state["pending_question"] and state["pending_bullets"]:
        _questions(state)
    else:   # should never happen; offer a clean way out instead of an empty form
        st.error("The agent stopped unexpectedly. Click Start over to try again.")
    if st.button("Start over"):
        del st.session_state[_KEY]
        st.rerun()