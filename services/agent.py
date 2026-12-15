"""Career Wingman agent: the tools it can use and the state it works on. The loop that lets Gemini pick tools comes next."""
import json
import re

from config import IMPACT_SECTIONS
from services.checks import check_action_verbs, check_numbers, select_action_verb_bullets
from services.cv_reader import parse_cv
from services.rewriter import check_no_new_facts, pick_weakest
from services.rewriter import rewrite_bullets as ai_rewrite_bullets
from services.scoring import score_cv as full_score


# ---------- Agent state ----------
def new_agent_state(cv_text, jd_text, role, name=""):
    """Start a fresh agent run. The agent edits a working copy; the original CV stays untouched."""
    return {
        "original_cv_text": cv_text,
        "cv_text": cv_text,          # working copy the agent improves
        "jd_text": jd_text,
        "role": role,
        "name": name,
        "steps": [],                 # every tool call, for the on-screen steps and the log
        "pending_question": None,    # set by ask_student; the run pauses until the student answers
        "finished": False,
        "summary": "",
    }


def _jsonable(value, max_items=3):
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
    return _scores_only(result)

def _find_weak_bullets(state, n=3):
    items = parse_cv(state["cv_text"])
    impact = [b for s, b in items if any(k in s for k in IMPACT_SECTIONS)] or [b for _, b in items]
    _, no_number = check_numbers(impact)
    _, weak_verbs = check_action_verbs(select_action_verb_bullets(items))
    return {"bullets": pick_weakest(impact, no_number, weak_verbs, n=int(n))}


def _as_pair(item):
    """Accept a rewrite as an object (.original/.rewrite), a dict, or a tuple (original, rewrite)."""
    if isinstance(item, (tuple, list)):
        return item[0], item[1]
    if isinstance(item, dict):
        return item["original"], item["rewrite"]
    return item.original, item.rewrite


def _rewrite_bullets(state, bullets):
    rewrites = ai_rewrite_bullets(list(bullets), state["role"], state["jd_text"])
    if not isinstance(rewrites, (list, tuple)):   # your rewriter returns a Rewrites object: the list is in .items
        rewrites = rewrites.items
    applied, rejected = [], []
    for item in rewrites:
        original, rewrite = _as_pair(item)
        if not check_no_new_facts(original, rewrite):
            rejected.append({"original": original, "reason": "the rewrite added a number that isn't in the CV"})
            continue
        # PDF text breaks long bullets across lines, so match the words with any spacing between them
        pattern = r"\s+".join(re.escape(word) for word in original.split())
        new_text, count = re.subn(pattern, lambda _match: rewrite, state["cv_text"], count=1)
        if count:
            state["cv_text"] = new_text
            applied.append({"before": original, "after": rewrite})
        else:
            rejected.append({"original": original, "reason": "couldn't find this bullet in the CV"})
    return {"applied": applied, "rejected": rejected}

def _ask_student(state, question):
    state["pending_question"] = question
    return {"status": "waiting_for_student", "question": question}


def _finish(state, summary):
    state["finished"] = True
    state["summary"] = summary
    return {"status": "finished"}


# ---------- What Gemini sees: tool names, descriptions and arguments ----------
# These have no body on purpose: Gemini reads the name, the docstring and the arguments
# to decide which tool to call. run_tool() below does the real work.
def score_cv() -> dict:
    """Score the current version of the student's CV against the job description. Returns the overall score out of 100, the score for each rubric area and any areas that couldn't be scored. Call this first, and again after every rewrite."""


def find_weak_bullets(n: int = 3) -> dict:
    """Find the n weakest experience and project bullets in the current CV: bullets with no numbers and/or a weak opening verb. Use this before rewrite_bullets."""


def rewrite_bullets(bullets: list[str]) -> dict:
    """Rewrite the given bullets following the VGSoM CV guidelines, using only facts already in them, and apply the accepted rewrites to the CV. Pass the bullets exactly as find_weak_bullets returned them. Returns which rewrites were applied and which were rejected."""


def ask_student(question: str) -> dict:
    """Ask the student one short question when you need a fact that isn't in the CV, such as a missing number. Never guess the answer. The run pauses until the student replies."""


def finish(summary: str) -> dict:
    """End the run when the target score is reached, after 3 rounds, or when no further improvement is possible. summary: 2-3 sentences on what changed and what the student should do next."""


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
            result = _IMPLEMENTATIONS[name](state, **(args or {}))
        except Exception as err:
            result = {"error": f"{name} failed: {err}"}
    state["steps"].append({"tool": name, "args": dict(args or {}), "result": result})
    return result