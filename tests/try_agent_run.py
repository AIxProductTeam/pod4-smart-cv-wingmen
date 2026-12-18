"""Run the full Career Wingman agent on one CV from the terminal and watch every step.

Run from the project folder:
    python -m tests.try_agent_run "<path to a CV .pdf/.docx>" "<path to a JD .txt>" "Consulting"
Optional 4th argument: a target score, e.g. 60.

If the agent asks for numbers, it asks one question per bullet: type an answer for each
(e.g. "4 members" or "40% fewer defects") or just press Enter to skip that bullet.
"""
import json
import sys

from services.agent import new_agent_state, run_agent
from services.cv_reader import read_cv


def show_step(step):
    tool, result = step["tool"], step["result"]
    if "error" in result:
        print(f"  ! {tool}: {result['error']}")
    elif tool == "score_cv":
        print(f"  - score_cv -> {result.get('total')}")
    elif tool == "find_weak_bullets":
        print(f"  - find_weak_bullets -> {len(result.get('bullets', []))} bullets")
        for b in result.get("bullets", []):
            print(f"      * {b[:90]}")
    elif tool == "rewrite_bullets":
        used = sum(a.get("used_student_facts", False) for a in result.get("applied", []))
        print(f"  - rewrite_bullets{f' ({used} with your numbers)' if used else ''}: "
              f"{len(result.get('applied', []))} applied, {len(result.get('rejected', []))} rejected, "
              f"new score {result.get('new_score')} (gain {result.get('gain')})")
        for a in result.get("applied", []):
            print(f"      before: {a['before'][:90]}\n      after:  {a['after'][:90]}")
        for r in result.get("rejected", []):
            print(f"      rejected: {r['original'][:60]}... ({r['reason']})")
        if result.get("undone"):
            print(f"      {result['undone']}")
    elif tool == "ask_student":
        print(f"  - ask_student: asking about {result.get('bullets_asked')} bullets")
    elif tool == "finish":
        print("  - finish")
    else:
        print(f"  - {tool}: {json.dumps(result)[:120]}")


def main():
    cv_path, jd_path, role = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(cv_path, "rb") as f:
        cv_text = read_cv(f)
    with open(jd_path, encoding="utf-8") as f:
        jd_text = f.read()

    state = new_agent_state(cv_text, jd_text, role)
    if len(sys.argv) > 4:
        state["target"] = int(sys.argv[4])

    print(f"\nCareer Wingman: target {state['target']}\n")
    state = run_agent(state, on_step=show_step)
    while state["pending_question"]:
        print(f"\n  Agent: {state['pending_question']}")
        answers = []
        for i, item in enumerate(state["pending_bullets"], 1):
            print(f"\n  [{i}] {item['bullet'][:100]}\n      {item['question']}")
            answers.append(input("      Your answer: ").strip())
        print()
        state = run_agent(state, student_answer=answers, on_step=show_step)

    print("\n=== Result ===")
    print(f"Stopped because: {state['stop_reason']}")
    print(f"Score: {state['score_start']} -> {state['score_now']}")
    print(f"Rounds: {state['rounds']}, tool calls: {state['tool_calls']}, questions: {state['questions']}")
    print(f"Message to the student: {state['summary']}")
    for b in state.get("still_to_fix", []):
        print(f"  still to fix: {b[:90]}")
    print(f"Original CV untouched: {state['original_cv_text'] == cv_text}")
    print(f"Working copy changed: {state['cv_text'] != cv_text}")


if __name__ == "__main__":
    main()