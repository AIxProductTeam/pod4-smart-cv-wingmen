"""Try each agent tool by hand on one CV (no agent loop yet).

Run from the project folder:
    python -m tests.try_agent_tools "<path to a CV .pdf/.docx>" "<path to a JD .txt>" "Consulting"
"""
import json
import sys

from services.agent import new_agent_state, run_tool
from services.cv_reader import read_cv


def show(title, result):
    print(f"\n=== {title} ===")
    print(json.dumps(result, indent=2, ensure_ascii=False)[:1500])


def main():
    cv_path, jd_path, role = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(cv_path, "rb") as f:
        cv_text = read_cv(f)
    with open(jd_path, encoding="utf-8") as f:
        jd_text = f.read()

    state = new_agent_state(cv_text, jd_text, role)

    before = run_tool("score_cv", {}, state)
    show("1. score_cv (before)", before)

    weak = run_tool("find_weak_bullets", {"n": 3}, state)
    show("2. find_weak_bullets", weak)

    show("3. rewrite_bullets", run_tool("rewrite_bullets", {"bullets": weak.get("bullets", [])}, state))

    after = run_tool("score_cv", {}, state)
    show("4. score_cv (after)", after)

    show("5. ask_student", run_tool("ask_student", {"question": "How many people were on that team?"}, state))
    show("6. unknown tool (should be an error, not a crash)", run_tool("make_coffee", {}, state))

    print(f"\nOverall score: {before.get('total')} -> {after.get('total')}")
    print(f"Working copy changed: {state['cv_text'] != state['original_cv_text']}")
    print(f"Original kept intact: {state['original_cv_text'] == cv_text}")
    print(f"Steps logged: {len(state['steps'])}")


if __name__ == "__main__":
    main()