"""Career Wingman agent: its tools, its rules, and the loop that lets Gemini pick the next tool.

How a run works:
    state = new_agent_state(cv_text, jd_text, role, name)
    state = run_agent(state)                      # runs until it stops or asks the student something
    if state["pending_question"]:                 # paused: show the question, get the answer, then
        state = run_agent(state, student_answer)  # carry on the same run

Gemini decides WHICH tool to use next. The code decides WHEN to stop: target reached,
no progress, budget used, or Gemini calls finish. The limits live in config.py.
"""
import json
import re

from google.genai import types

from config import (
    ACTION_VERB_TITLE_PATTERN,
    AGENT_MAX_QUESTIONS,
    AGENT_MAX_ROUNDS,
    AGENT_MAX_TOOL_CALLS,
    AGENT_MIN_GAIN,
    AGENT_PATIENCE,
    AGENT_TARGET_SCORE,
    IMPACT_SECTIONS,
    MAX_BULLET_CHARS,
)
from services.checks import check_action_verbs, check_numbers, select_action_verb_bullets
from services.cv_reader import parse_cv
from services.gemini_client import generate
from services.rewriter import check_no_new_facts, pick_weakest
from services.rewriter import rewrite_bullets as ai_rewrite_bullets
from services.scoring import score_cv as full_score


# ---------- Agent state ----------
def new_agent_state(cv_text, jd_text, role, name="", target=AGENT_TARGET_SCORE):
    """Start a fresh agent run. The agent edits a working copy; the original CV stays untouched."""
    return {
        "original_cv_text": cv_text,
        "cv_text": cv_text,          # working copy the agent improves
        "jd_text": jd_text,
        "role": role,
        "name": name,
        "target": target,
        "steps": [],                 # every tool call, for the on-screen steps and the log
        "pending_question": None,    # set by ask_student; the run pauses until the student answers
        "student_answers": [],       # [{"bullet": ..., "question": ..., "answer": ...}]
        "pending_bullets": [],       # [{"bullet": ..., "question": ...}] while waiting for the student
        "facts": {},                 # bullet -> the student's answer for it (used automatically when rewriting)
        "asked": [],                 # bullets already asked about, so the agent never asks twice
        "facts_used": [],            # answered bullets whose answer made it into the CV
        "fact_notes": {},            # answered bullet -> why its answer couldn't be used
        "finished": False,
        "stop_reason": "",           # target / no_progress / budget / finished / error
        "summary": "",               # the message shown to the student at the end
        # counters and memory for the loop
        "contents": [],              # the conversation with Gemini (kept so a paused run can resume)
        "pending_parts": [],         # tool results waiting to be sent along with the student's answer
        "rounds": 0,
        "tool_calls": 0,
        "questions": 0,
        "score_start": None,
        "score_now": None,
        "low_gain_rounds": 0,        # low-gain rounds in a row (see AGENT_PATIENCE)
        "rewritten": [],             # bullets already rewritten (and their rewrites), so none is rewritten twice
    }


def _jsonable(value, max_items=6):
    """Make a tool result safe to send back to Gemini: plain JSON, with long lists cut short."""
    data = json.loads(json.dumps(value, default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o)))

    def trim(v):
        if isinstance(v, list):
            return [trim(x) for x in v[:max_items]]
        if isinstance(v, dict):
            return {k: trim(x) for k, x in v.items()}
        return v

    return trim(data)


# ---------- Tool implementations (they read and change the state) ----------
_KEEP_LISTS = {"areas_missing", "missing", "areas_used"}


def _scores_only(value, key=None):
    """Keep numbers and short labels only. Drops CV text, bullets and flagged lists, so no personal details reach Gemini."""
    if isinstance(value, dict):
        kept = {k: _scores_only(v, k) for k, v in value.items()}
        return {k: v for k, v in kept.items() if v is not None and v != {}}
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= 40 and key not in ("safe_text", "cv_text") else None
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value][:6] if key in _KEEP_LISTS else None
    return None


def _score_cv(state):
    result = full_score(state["cv_text"], state["jd_text"], state["role"], state["name"])
    result = json.loads(json.dumps(result, default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o)))
    result = _scores_only(result)
    total = _total(result)
    if total is not None:
        state["score_now"] = total
    return result


def _total(score_result):
    """The overall score out of 100 from a score_cv result (None if it couldn't be scored)."""
    for key in ("total", "overall", "score"):
        value = (score_result or {}).get(key)
        if isinstance(value, (int, float)):
            return round(value)
    return None


_MONTH_YEAR = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*['’]?\s*\d{2,4}\b", re.I)


def _is_real_bullet(text):
    """Skip lines the PDF reader mixed in that aren't bullets: dates, project titles, company names and headings."""
    words = re.findall(r"[A-Za-z][A-Za-z&.'’-]*", text)
    if re.search(r"\S\s*[•●▪■◦]", text):   # a bullet mark mid-line = two table rows merged by the PDF reader
        return False
    if len(words) < 5 or _MONTH_YEAR.search(text) or ACTION_VERB_TITLE_PATTERN.match(text.strip()):
        return False
    capitalised = sum(w[0].isupper() for w in words)
    return capitalised / len(words) < 0.7   # "Apex Engineering Services Private Limited" is a name, not a bullet


def _find_weak_bullets(state, n=3, skip_rewritten=True):
    items = [(s, b) for s, b in parse_cv(state["cv_text"]) if _is_real_bullet(b)]
    impact = [b for s, b in items if any(k in s for k in IMPACT_SECTIONS)] or [b for _, b in items]
    if skip_rewritten:   # the agent shouldn't pick bullets it already rewrote (the student's to-do list still can)
        done = state.get("rewritten", [])
        impact = [b for b in impact if not any(b.strip() in t or t in b for t in done)]
    _, no_number = check_numbers(impact)
    _, weak_verbs = check_action_verbs(select_action_verb_bullets(items))
    weak_verbs = [b for b in weak_verbs if not _strong_after_role(b)]
    return {"bullets": pick_weakest(impact, no_number, weak_verbs, n=int(n))}


def _strong_after_role(bullet):
    """VGSoM's PoR format starts with the role ("Coordinator, Consulting Club: organised 6 …").
    That's correct, so judge the verb after the colon instead of the role."""
    head, colon, rest = bullet.partition(":")
    if not colon or len(head) > 60 or not rest.strip():
        return False
    score, _ = check_action_verbs([rest.strip()])
    return score == 100


def _as_pair(item):
    """Accept a rewrite as an object (.original/.rewrite), a dict, or a tuple (original, rewrite)."""
    if isinstance(item, (tuple, list)):
        return item[0], item[1]
    if isinstance(item, dict):
        return item["original"], item["rewrite"]
    return item.original, item.rewrite


def _key(bullet):
    return " ".join(str(bullet).split())


_PLACEHOLDER = re.compile(
    r"\s*[,;]?\s*(?:\w+ly\s+)?(?:(?:resulting in|leading to|delivering|achieving|driving|with|by|of)\s+)?\[[^\]]*\]",
    re.IGNORECASE)


_DANGLING = re.compile(
    r"(?:[\s,;:-]+(?:to|in|by|with|for|of|and|while|thereby|resulting|leading|yielding|driving|delivering|"
    r"achieving|ensuring|enabling|improving|increasing|reducing|successfully|significantly))+\s*$",
    re.IGNORECASE)


def _clean(rewrite):
    """Remove placeholders like '[add metric]' so they never end up in the student's CV,
    and the half-sentence they leave behind ('... alongside the manager to')."""
    text = str(rewrite)
    if "[" in text:
        text = _PLACEHOLDER.sub("", text)
        text = re.sub(r"\s*\[[^\]]*\]?", "", text)      # any other bracket, even an unclosed one
        text = _DANGLING.sub("", text)
    return text.strip(" ,;.:-")


_FACT_RULES = f"""You rewrite MBA CV bullets using facts the student just gave you.
For each bullet you get the bullet, the question the student was asked, and the student's answer.
Rules:
- Start with a strong past-tense action verb. No full stop at the end. One line, under {MAX_BULLET_CHARS} characters.
- Use the student's numbers exactly as given, in the place the question asked about.
- Don't add any number, tool, result or claim that isn't in the bullet or the answer. Don't add vague outcomes.
- If the answer is unclear or doesn't fit the bullet, rewrite the bullet without it.
Return a JSON list of rewrites, one per bullet, in the same order."""


def _fact_key(state, bullet):
    """The answered bullet this text belongs to (Gemini may pass it slightly longer or shorter)."""
    key = _key(bullet)
    if key in state["facts"]:
        return key
    for k in state["facts"]:
        if key.startswith(k) or k.startswith(key):
            return k
    return None


def _rewrite_with_facts(state, bullets):
    """Rewrite bullets the student gave numbers for. The rewrites come back in order, so no text matching is needed."""
    asked = {_key(a["bullet"]): a["question"] for a in state["student_answers"]}
    lines = [f"{i}. Bullet: {b}\n   Question asked: {asked.get(_fact_key(state, b), '')}\n"
             f"   Student's answer: {state['facts'][_fact_key(state, b)]}"
             for i, b in enumerate(bullets, 1)]
    config = types.GenerateContentConfig(system_instruction=_FACT_RULES, temperature=0,
                                         response_mime_type="application/json", response_schema=list[str])
    reply = generate("\n".join(lines), config=config)
    rewrites = reply.parsed if reply.parsed is not None else json.loads(reply.text)
    if len(rewrites) != len(bullets):
        raise ValueError("Gemini returned a different number of rewrites than bullets")
    return list(zip(bullets, rewrites))


def _rewrite_bullets(state, bullets):
    done = state.setdefault("rewritten", [])   # every before/after text from earlier rounds
    rejected = [{"original": b, "reason": "already rewritten in this run"}
                for b in bullets if any(b.strip() in text for text in done)]
    bullets = [b for b in bullets if not any(b.strip() in text for text in done)]
    with_facts = [b for b in bullets if _fact_key(state, b)]
    without = [b for b in bullets if not _fact_key(state, b)]

    pairs = []
    if with_facts:    # the student's numbers, matched to their own bullet
        pairs += _rewrite_with_facts(state, with_facts)
    if without:       # your rewriter, exactly as before
        rewrites = ai_rewrite_bullets(without, state["role"], state["jd_text"])
        if not isinstance(rewrites, (list, tuple)):   # your rewriter returns a Rewrites object: the list is in .items
            rewrites = rewrites.items
        pairs += [_as_pair(item) for item in rewrites]

    applied = []
    for original, rewrite in pairs:
        rewrite = _clean(rewrite)
        fact_key = _fact_key(state, original)
        facts = state["facts"].get(fact_key, "") if fact_key else ""
        # Numbers in the rewrite must come from the bullet itself or from the student's answer for it
        if not rewrite or not check_no_new_facts(f"{original} {facts}", rewrite):
            reason = "the rewrite added a number that isn't in the CV or your answer"
            rejected.append({"original": original, "reason": reason})
            if fact_key:
                state["fact_notes"][fact_key] = reason
            continue
        # PDF text breaks long bullets across lines, so match the words with any spacing between them
        pattern = r"\s+".join(re.escape(word) for word in original.split())
        new_text, count = re.subn(pattern, lambda _match: rewrite, state["cv_text"], count=1)
        if count:
            state["cv_text"] = new_text
            answer_numbers = re.findall(r"\d+(?:\.\d+)?", facts)
            used = bool(answer_numbers) and any(n in rewrite for n in answer_numbers)
            applied.append({"before": original, "after": rewrite, "used_student_facts": used})
            done.extend([original, rewrite])
            if fact_key and used:
                state["facts_used"].append(fact_key)
            elif fact_key:
                state["fact_notes"][fact_key] = "your answer wasn't clear enough to place in this bullet, so it was left out"
        else:
            rejected.append({"original": original, "reason": "couldn't find this bullet in the CV"})
            if fact_key:
                state["fact_notes"][fact_key] = "couldn't find this bullet in the CV"
    return {"applied": applied, "rejected": rejected}


_DEFAULT_QUESTION = "Any numbers for this one? (team size, %, money, time saved, users)"


def _ask_student(state, bullets, questions=()):
    """One question per bullet, so each answer belongs to its own bullet. Never asks about a bullet twice."""
    questions = list(questions) + [""] * len(bullets)
    pairs = [{"bullet": b, "question": (q or _DEFAULT_QUESTION).strip()}
             for b, q in zip(bullets, questions)
             if _key(b) not in state["asked"] and not re.search(r"\d", b)][:3]
    if not pairs:
        return {"error": "These bullets already have numbers or were already asked about. "
                         "Rewrite them without a question, or pick other bullets."}
    state["asked"] += [_key(p["bullet"]) for p in pairs]
    state["pending_bullets"] = pairs
    state["pending_question"] = "Add a number to each bullet if you can (leave blank to skip)"
    return {"status": "waiting_for_student", "bullets_asked": len(pairs)}


_SKIP_WORDS = {"", "skip", "no", "none", "na", "n/a", "don't know", "dont know", "-"}


def _take_answers(state, student_answer):
    """Match the student's answers to the bullets asked: a list (same order), a dict {bullet: answer} or one string."""
    pending = state["pending_bullets"]
    if isinstance(student_answer, dict):
        by_key = {_key(k): v for k, v in student_answer.items()}
        answers = [by_key.get(_key(p["bullet"]), "") for p in pending]
    elif isinstance(student_answer, (list, tuple)):
        answers = list(student_answer) + [""] * len(pending)
    else:
        answers = [student_answer] + [""] * len(pending)
    answered = 0
    for p, answer in zip(pending, answers):
        answer = str(answer or "").strip()
        state["student_answers"].append({**p, "answer": answer})
        if answer.lower() not in _SKIP_WORDS:
            state["facts"][_key(p["bullet"])] = answer
            answered += 1
    state["pending_bullets"] = []
    return {"answered": answered, "skipped": len(pending) - answered,
            "note": "Their answers are attached automatically."}


def _finish(state, summary):
    state["finished"] = True
    state["summary"] = summary
    return {"status": "finished"}


# ---------- What Gemini sees: tool names, descriptions and arguments ----------
# These have no body on purpose: Gemini reads the name, the docstring and the arguments
# to decide which tool to call. run_tool() below does the real work.
def score_cv() -> dict:
    """Score the current version of the student's CV against the job description. Returns the overall score out of 100, the score for each rubric area and any areas that couldn't be scored. You rarely need this: the run starts with a score, and every rewrite_bullets result already includes the new score."""


def find_weak_bullets(n: int = 3) -> dict:
    """Find the n weakest experience and project bullets in the current CV: bullets with no numbers and/or a weak opening verb. Use this before rewrite_bullets, and again after a rewrite to get the next weakest bullets."""


def rewrite_bullets(bullets: list[str]) -> dict:
    """Rewrite the given bullets following the VGSoM CV guidelines and apply the accepted rewrites to the CV. Pass the bullets exactly as find_weak_bullets returned them. Any numbers the student gave for these bullets are used automatically. Returns the rewrites applied and rejected, and the new overall score."""


def ask_student(bullets: list[str], questions: list[str]) -> dict:
    """Ask the student for missing numbers. bullets: up to 3 bullets exactly as find_weak_bullets returned them. questions: one short, specific question per bullet, in the same order (e.g. "How many reports did you prepare per day?"). Never guess the answers. The run pauses until the student replies; their answers are then attached to each bullet automatically."""


def finish(summary: str) -> dict:
    """End the run when no further useful improvement is possible. summary: 2-3 short sentences to the student on what changed and what they should do next."""


TOOL_DECLARATIONS = [score_cv, find_weak_bullets, rewrite_bullets, ask_student, finish]

_IMPLEMENTATIONS = {
    "score_cv": _score_cv,
    "find_weak_bullets": _find_weak_bullets,
    "rewrite_bullets": _rewrite_bullets,
    "ask_student": _ask_student,
    "finish": _finish,
}


def run_tool(name, args, state):
    """Run one tool by name, record the step, and return a JSON-safe result for Gemini. A failing tool never crashes the run."""
    if name not in _IMPLEMENTATIONS:
        result = {"error": f"Unknown tool: {name}"}
    else:
        try:
            result = _jsonable(_IMPLEMENTATIONS[name](state, **(args or {})))
        except Exception as err:
            result = {"error": f"{name} failed: {err}"}
    state["steps"].append({"tool": name, "args": dict(args or {}), "result": result})
    return result


# ---------- The agent's rules (system instruction) ----------
AGENT_RULES = f"""You are Career Wingman, an AI agent that improves an MBA student's CV for one job description,
following the VGSoM CV guidelines.

GOAL: raise the CV's overall score (out of 100) to the target score you are given, by improving the
weakest experience, project and responsibility bullets.

HOW TO WORK, one tool at a time:
1. find_weak_bullets to get the weakest bullets.
2. Rewording alone adds only 1-2 points; real numbers add the most. So if the weak bullets have no
   numbers, FIRST call ask_student with those bullets and one short, specific question per bullet.
   Ask for ONE number per question (e.g. "How many people were on the team?"), never two or three
   things at once, and never about numbers the bullet already has. You can call ask_student {AGENT_MAX_QUESTIONS} times per run,
   and never about the same bullet twice.
3. When the student answers, the code rewrites the answered bullets for you and reports the new score.
   Rewrite any bullets they skipped yourself with rewrite_bullets, then move on.
4. Read the new score in the rewrite_bullets result, then go back to step 1 for the next weakest bullets.
5. Call finish when nothing more can be improved, with a 2-3 sentence summary for the student.

RULES YOU MUST FOLLOW:
- Never invent facts, numbers, tools or results. Only facts already in the CV or given by the student.
- Never rewrite the same bullet twice.
- Don't stuff job description keywords into bullets where they don't truthfully belong; improve the CV,
  not just the score.
- Tool results contain scores and bullets only. If a tool returns an error, try a different step or finish.
- The run also stops on its own when the target is reached, when a round adds fewer than
  {AGENT_MIN_GAIN} points, or after {AGENT_MAX_ROUNDS} rewrite rounds, so make each round count:
  rewrite the 2-3 weakest bullets together.
"""


def _kickoff_message(state, first_score):
    return (
        f"Target score: {state['target']}. Current overall score: {state['score_now']}.\n"
        f"Role: {state['role']}.\n"
        f"Score details: {json.dumps(first_score)}\n"
        "Start improving the CV."
    )


# ---------- Stopping ----------
def _still_to_fix(state):
    """The weakest bullets left, for the student's to-do list (shown on screen, never sent to Gemini)."""
    try:
        return _find_weak_bullets(state, n=3, skip_rewritten=False)["bullets"]
    except Exception:
        return []


def _stop(state, reason, detail=""):
    """End the run in code, whatever Gemini wanted to do next, and write the message for the student."""
    start, now, target = state["score_start"], state["score_now"], state["target"]
    if start is None:
        change = ""
    elif now == start:
        change = f"Your CV scores {now}."
    else:
        change = f"Your CV went from {start} to {now}."
    messages = {
        "target": f"Done! {change} That reaches the target of {target}.",
        "no_progress": f"{change} This is as far as I can go with what's in your CV. "
                       "To go further, add real numbers (team size, %, money, time saved) to the bullets below.",
        "budget": f"{change} I've used my improvement budget for this run. The bullets below still need work.",
        "error": f"I had to stop because of a problem: {detail}. {change} Your improvements so far are kept.",
    }
    if reason == "finished":
        state["summary"] = f"{change} {state['summary']}".strip()
    else:
        state["summary"] = messages.get(reason, change)
    state["stop_reason"] = reason
    state["finished"] = True
    state["pending_question"], state["pending_bullets"] = None, []
    state["still_to_fix"] = [] if reason == "target" else _still_to_fix(state)
    state["unused_answers"] = [
        {"bullet": a["bullet"], "answer": a["answer"],
         "reason": state["fact_notes"].get(_key(a["bullet"]), "the run stopped before this bullet was rewritten")}
        for a in state["student_answers"]
        if _key(a["bullet"]) in state["facts"] and _key(a["bullet"]) not in state["facts_used"]]
    return state


def _after_rewrite(state, result, cv_before, score_before):
    """Code checks the AI: re-score after every round, undo a round that made the CV worse,
    and decide if the run must stop. Returns the stop reason, or "" to carry on."""
    state["rounds"] += 1
    gain = 0
    if result.get("applied"):
        new_score = _total(_score_cv(state))
        if new_score is None:
            return "error"
        gain = new_score - score_before
        used_facts = any(a.get("used_student_facts") for a in result["applied"])
        if gain < 0 and not used_facts:   # made the CV worse: undo it (but never drop the student's own numbers)
            state["cv_text"], state["score_now"] = cv_before, score_before
            result["undone"] = "This round lowered the score, so it was undone."
        if state["score_now"] >= state["target"]:
            result["new_score"], result["gain"] = state["score_now"], gain
            return "target"
    result["new_score"], result["gain"] = state["score_now"], gain

    if gain < AGENT_MIN_GAIN:   # low-gain round (including one where nothing could be applied)
        state["low_gain_rounds"] = state.get("low_gain_rounds", 0) + 1
        if state["low_gain_rounds"] >= AGENT_PATIENCE:
            return "no_progress"
        if state["questions"] < AGENT_MAX_QUESTIONS:
            result["note"] = ("Small gain: rewording alone adds little. Before the next rewrite, "
                              "ask the student for real numbers for those bullets.")
    else:
        state["low_gain_rounds"] = 0

    if state["rounds"] >= AGENT_MAX_ROUNDS:
        return "budget"
    return ""


# ---------- The loop ----------
def _config():
    return types.GenerateContentConfig(
        system_instruction=AGENT_RULES,
        tools=TOOL_DECLARATIONS,
        # We run the tools ourselves, so the code can check every step
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        # No temperature=0 here: Google advises keeping Gemini 3 models at the default for tool use
    )


def _response_part(call, result):
    return types.Part(function_response=types.FunctionResponse(id=call.id, name=call.name, response=result))


def run_agent(state, student_answer=None, on_step=None):
    """Run the agent until it stops or pauses for the student. Call again with student_answer to resume.

    on_step(step) is called after every tool, so the app can show live progress.
    Any unexpected error ends the run cleanly with its reason, so the app never gets stuck half-way.
    """
    try:
        return _run_agent(state, student_answer, on_step)
    except Exception as err:
        return _stop(state, "error", f"{type(err).__name__}: {err}")


def _run_agent(state, student_answer=None, on_step=None):
    def logged(name, args):
        result = run_tool(name, args, state)
        if on_step:
            on_step(state["steps"][-1])
        return result

    if state["finished"]:
        return state

    # --- Resume after a question, or start a new run ---
    if state["pending_question"]:
        if student_answer is None:
            return state   # still waiting for the student
        # The answers stay with the code (matched to their bullets), and the code rewrites those bullets
        # straight away, so an answer can never be forgotten. Gemini only hears the outcome.
        answered = [p["bullet"] for p in state["pending_bullets"]]
        response = _take_answers(state, student_answer)
        answered = [b for b in answered if _fact_key(state, b)]
        stop_reason = ""
        if answered:
            cv_before, score_before = state["cv_text"], state["score_now"]
            result = run_tool("rewrite_bullets", {"bullets": answered}, state)
            stop_reason = _after_rewrite(state, result, cv_before, score_before)
            if on_step:
                on_step(state["steps"][-1])
            response = {**response, "note": "Their answers were applied by the code.",
                        "rewrite": {"applied": len(result.get("applied", [])), "rejected": len(result.get("rejected", [])),
                                    "new_score": result.get("new_score"), "gain": result.get("gain")}}
        state["pending_parts"].append(_response_part(state.pop("pending_call"), response))
        state["contents"].append(types.Content(role="user", parts=state["pending_parts"]))
        state["pending_parts"], state["pending_question"] = [], None
        if stop_reason:
            return _stop(state, stop_reason)
    elif not state["contents"]:
        first = logged("score_cv", {})   # the code scores first, so we always know the starting point
        if _total(first) is None:
            return _stop(state, "error", first.get("error", "the CV couldn't be scored"))
        state["score_start"] = state["score_now"]
        if state["score_now"] >= state["target"]:
            return _stop(state, "target")
        state["contents"] = [types.Content(role="user", parts=[types.Part(text=_kickoff_message(state, first))])]

    # --- Gemini picks a tool, the code runs it, the result goes back; repeat ---
    while True:
        if state["tool_calls"] >= AGENT_MAX_TOOL_CALLS:
            return _stop(state, "budget")
        try:
            reply = generate(state["contents"], config=_config())
        except Exception as err:
            return _stop(state, "error", f"the AI service didn't respond ({err})")

        content = reply.candidates[0].content if reply.candidates else None
        if content is None:
            return _stop(state, "error", "the AI service returned an empty reply")
        state["contents"].append(content)   # keep Gemini's turn exactly as sent (it carries its reasoning signatures)

        calls = reply.function_calls or []
        if not calls:   # Gemini answered in text instead of calling a tool: treat it as finishing
            state["summary"] = (reply.text or "").strip()
            return _stop(state, "finished")

        parts, stop_reason, paused = [], "", False
        for call in calls:
            name, args = call.name, dict(call.args or {})
            state["tool_calls"] += 1

            if name == "ask_student":
                if state["questions"] >= AGENT_MAX_QUESTIONS or paused:
                    result = {"error": "No more questions allowed in this run. Continue without it or finish."}
                    state["steps"].append({"tool": name, "args": args, "result": result})
                    if on_step:
                        on_step(state["steps"][-1])
                else:
                    result = logged(name, args)
                    if "error" not in result:
                        state["questions"] += 1
                        state["pending_call"], paused = call, True
                        continue   # its result is the student's answers, sent when the run resumes

            elif name == "rewrite_bullets":
                cv_before, score_before = state["cv_text"], state["score_now"]
                result = run_tool(name, args, state)
                stop_reason = _after_rewrite(state, result, cv_before, score_before) or stop_reason
                if on_step:   # shown after re-scoring, so the step includes the new score
                    on_step(state["steps"][-1])

            else:
                result = logged(name, args)

            parts.append(_response_part(call, result))

        if state["finished"] and not stop_reason:   # Gemini called finish
            return _stop(state, "finished")
        if stop_reason:
            return _stop(state, stop_reason)
        if paused:
            state["pending_parts"] = parts
            return state
        state["contents"].append(types.Content(role="user", parts=parts))
