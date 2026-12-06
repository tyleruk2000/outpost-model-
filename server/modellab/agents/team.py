"""A planner, workers running at the same time, a judge, and a single agent on the same task.

Each "agent" here is only a separate series of model calls with its own messages.
They share no memory: a worker sees its own question and its own tool results, never
another worker's. The steps:

1. **Plan.** One call splits the task into separate questions (JSON, checked by code).
2. **Fan out.** Each question goes to a worker: a tool-use loop of its own. Up to
   ``MAX_WORKERS`` run at the same time, in threads. Whether Ollama computes them at
   the same time depends on its own settings; the timeline shows what happened.
3. **Gather.** Code joins the workers' answers into one numbered answer (no model).
4. **Judge.** One call (optionally another model) reads the questions and the gathered
   answers and says, as JSON, whether each is correct. It has no tools and no notes.
   The code check then says whether it was right, so the judge itself is measured.
5. **Single agent.** For comparison, one tool-use loop is given the whole task.
"""

import json
from concurrent.futures import ThreadPoolExecutor

from .runner import SYSTEM, Ended, Run, read_plan, tool_loop
from .tasks import check, team_task

MAX_WORKERS = 3
PLAN_SCHEMA = {"type": "object", "required": ["questions"],
               "properties": {"questions": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5}}}
JUDGE_SCHEMA = {"type": "object", "required": ["verdicts"], "properties": {"verdicts": {"type": "array", "items": {
    "type": "object", "required": ["question", "correct", "reason"],
    "properties": {"question": {"type": "integer"}, "correct": {"type": "boolean"}, "reason": {"type": "string"}}}}}}
JUDGE_RUBRIC = ("You are a judge. For each numbered question, decide whether the numbered answer below it answers the "
                "question correctly and completely. You have no tools and cannot look anything up. Reply only with JSON: "
                "{\"verdicts\": [{\"question\": 1, \"correct\": true, \"reason\": \"...\"}]}, one verdict per question.")


def _worker(run: Run, index: int, question: str) -> dict:
    """One worker: its own tool-use loop on its own question. Failures are kept, not raised."""
    role = f"worker {index}"
    started = run.clock()
    try:
        answer, ended = tool_loop(run, question, role=role, system=SYSTEM), "answer"
        detail = None
    except Ended as end:
        answer, ended, detail = None, end.reason, end.detail
    return {"index": index, "question": question, "role": role, "answer": answer, "ended": ended, "detail": detail,
            "started_ms": started, "ended_ms": run.clock()}


def _judge(run: Run, model: str, questions: list[str], answers: list[str | None]) -> dict:
    lines = "\n".join(f"Question {i}: {q}\nAnswer {i}: {a or '(no answer)'}" for i, (q, a) in enumerate(zip(questions, answers), 1))
    message = run.call("judge", [{"role": "system", "content": JUDGE_RUBRIC}, {"role": "user", "content": lines}],
                       model=model, format=JUDGE_SCHEMA)
    try:
        verdicts = json.loads(message.get("content") or "").get("verdicts")
        assert isinstance(verdicts, list)
        clean = {}
        for v in verdicts:
            if isinstance(v, dict) and type(v.get("question")) is int and type(v.get("correct")) is bool:
                clean.setdefault(v["question"], {"correct": v["correct"], "reason": str(v.get("reason", ""))[:500]})
    except (ValueError, AttributeError, AssertionError):
        return {"valid": False, "verdicts": {}}
    return {"valid": True, "verdicts": clean}


# [excerpt: agents_team]
def run_team(run: Run, judge_model: str) -> None:
    """Plan, fan out to workers at the same time, gather in code, judge, then run one agent alone."""
    task = team_task()
    record = run.record
    team = record["team"] = {"plan": None, "workers": [], "gathered": None, "judge": None, "single": None}
    try:
        reply = run.call("planner", [
            {"role": "system", "content": "Split the task into separate questions that can each be answered on its own. "
                                          "Reply only with JSON: {\"questions\": [\"...\", \"...\"]}."},
            {"role": "user", "content": task["question"]}], format=PLAN_SCHEMA)
        questions = read_plan(reply.get("content") or "", "questions", 5)
        team["plan"] = {"call": record["calls"][-1]["n"], "questions": questions, "valid": questions is not None}
        run.save()
        if questions is None:
            raise Ended("invalid_output", "The plan was not a JSON list of one to five questions.")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="agents-worker") as pool:
            workers = list(pool.map(lambda pair: _worker(run, *pair), enumerate(questions, 1)))
        team["workers"] = workers
        # Gathering is code, not a model: the answers in the plan's order, numbered.
        gathered = "\n".join(f"{w['index']}. {w['answer'] or '(no answer)'}" for w in workers)
        team["gathered"] = {"text": gathered, "checks": [check(p["check"], gathered, []) for p in task["parts"]]}
        run.save()
        judged = _judge(run, judge_model, questions, [w["answer"] for w in workers])
        team["judge"] = {"model": judge_model, "call": record["calls"][-1]["n"], **judged,
                         "agreement": _agreement(judged, workers, task)}
        run.save()
    except Ended as end:
        record.update(ended=end.reason, ended_detail=end.detail)
        if end.reason == "stopped":
            record["state"] = "stopped"
            return
    try:
        answer = tool_loop(run, task["question"], role="single agent", system=SYSTEM)
        team["single"] = {"answer": answer, "ended": "answer",
                          "checks": [check(p["check"], answer, []) for p in task["parts"]]}
    except Ended as end:
        team["single"] = {"answer": None, "ended": end.reason, "detail": end.detail,
                          "checks": [check(p["check"], None, []) for p in task["parts"]]}
        if end.reason == "stopped":
            record["state"] = "stopped"
# [/excerpt: agents_team]


def _agreement(judged: dict, workers: list[dict], task: dict) -> list[dict]:
    """For each worker's question, the judge's verdict beside the code's check of that answer.

    The code check uses the authored part whose question the worker's question matches
    best by shared words; when the plan's questions differ from the authored ones, the
    match is shown so it can be judged."""
    out = []
    for w in workers:
        words = set(w["question"].casefold().split())
        part = max(task["parts"], key=lambda p: len(words & set(p["question"].casefold().split())))
        code = check(part["check"], w["answer"], [])
        verdict = judged["verdicts"].get(w["index"]) if judged["valid"] else None
        out.append({"index": w["index"], "matched_part": part["question"], "code_passed": code["passed"],
                    "judge_correct": None if verdict is None else verdict["correct"],
                    "judge_reason": None if verdict is None else verdict["reason"],
                    "agree": None if verdict is None else verdict["correct"] == code["passed"]})
    return out


def finish_team(run: Run) -> None:
    record = run.record
    if record.get("state") == "running":
        record["state"] = "complete"
    calls = record["calls"]
    record["totals"] = {
        "model_calls": len(calls),
        "prompt_tokens": sum((c.get("usage") or {}).get("prompt_eval_count") or 0 for c in calls),
        "output_tokens": sum((c.get("usage") or {}).get("eval_count") or 0 for c in calls),
        "wall_ms": run.clock(),
    }
    gathered = (record.get("team") or {}).get("gathered")
    record["check"] = {"passed": bool(gathered) and all(c["passed"] for c in gathered["checks"]),
                       "rule": "Passes when the gathered answer contains 84, 39 and “Priya”."}
    run.save()

