"""B1: grounded BI via Ollama — LLM picks a read-only tool, data is fetched deterministically,
then the LLM answers strictly from the returned JSON (doc section 11).

Two LLM calls per question (select tool -> compose answer), both structured JSON via
Ollama's /api/chat format=json. The LLM never sees SQL and cannot call write paths:
dispatch() in bi_tools whitelists five read-only functions only.

Usage: uv run python scripts/ollama_bi.py "what products are low on shelf S1?" [--db data/inventory.db]
       uv run python scripts/ollama_bi.py --benchmark bench.jsonl   # {"q":..,"expect_tool":..,"answer":..}
"""
import json
import time
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(__file__))
from bi_tools import TOOL_SPECS, dispatch  # noqa: E402

OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL = os.environ.get("BI_MODEL", "qwen3:8b")

SELECT_SYS = """You route inventory questions to exactly one tool. Reply ONLY with JSON:
{"tool": "<name>", "args": {...}} or {"tool": "none", "args": {}}
Tools (all read-only):
""" + "\n".join(f"- {n}: args {s}" for n, s in TOOL_SPECS.items()) + """
If the question needs data no tool provides (e.g. pricing, weather), answer "none"."""

ANSWER_SYS = """You answer inventory questions using ONLY the JSON data provided.
Rules: cite numbers exactly; mention captured_at/observation_id when present; if the data
cannot answer the question, say so. Never invent products, counts or times. 3 sentences max."""


def chat(system, user, model=MODEL):
    body = {"model": model, "format": "json", "stream": False,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode())
    for attempt in range(3):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5)


def answer(question, db="data/inventory.db", model=MODEL, trace=None):
    sel = json.loads(chat(SELECT_SYS, question, model))
    tool, args = sel.get("tool"), sel.get("args", {})
    if tool == "none":
        return {"answer": "No read-only tool provides that data.", "tool": None}
    data = dispatch(tool, args, db_path=db)
    if "error" in data:
        return {"answer": f"Tool error: {data['error']}", "tool": tool}
    out = json.loads(chat(ANSWER_SYS,
                          f"Question: {question}\nData: {json.dumps(data)}", model))
    if trace is not None:
        trace.append({"q": question, "tool": tool, "args": args, "data_keys": list(data)})
    return {"answer": out.get("answer", str(out)), "tool": tool, "args": args}


def run_benchmark(path, db, model=MODEL):
    n = ok_tool = ok_ans = 0
    results = []
    for line in open(path):
        ex = json.loads(line)
        r = answer(ex["q"], db=db, model=model)
        n += 1
        tool_ok = r["tool"] == ex.get("expect_tool")
        ans_ok = all(s.lower() in r["answer"].lower() for s in ex.get("must_contain", []))
        ok_tool += tool_ok
        ok_ans += ans_ok
        results.append({"q": ex["q"], "tool_ok": tool_ok, "ans_ok": ans_ok,
                        "got": r["answer"], "tool": r["tool"],
                        "expect_tool": ex.get("expect_tool")})
    print(json.dumps({"n": n, "tool_selection_acc": round(ok_tool / max(n, 1), 3),
                      "answer_acc": round(ok_ans / max(n, 1), 3)}, indent=2))
    json.dump(results, open(path + ".results.json", "w"), indent=2)


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        run_benchmark(sys.argv[sys.argv.index("--benchmark") + 1],
                      db=os.environ.get("BI_DB", "data/inventory.db"))
    else:
        q = next((a for a in sys.argv[1:] if not a.startswith("--")), "what is low in stock?")
        print(json.dumps(answer(q, db=os.environ.get("BI_DB", "data/inventory.db")), indent=2))
