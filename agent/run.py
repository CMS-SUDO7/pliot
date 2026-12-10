"""에이전트 실행 (요구사항 5).

python -m agent.run --config configs/agent.yaml --questions data/eval/questions_dry_run.jsonl --output outputs/dry_run
  --replay           캐시만 읽어 같은 결과를 다시 만든다. 캐시에 없으면 [CacheMiss] 출력 후 종료 코드 2
  --mode baseline    검색과 도구 없이 모델만으로 답한다
  --cache-dir DIR    모델 응답 캐시 폴더 (기본값 outputs/llm_cache)

출력: <output>/answers.jsonl, <output>/traces/<question_id>.jsonl, <output>/run_args_agent.json
질문 파일에서는 question_id와 question만 읽는다. 정답 파일은 읽지 않는다.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from agent import tool_contracts as tc
from agent.model_client import CacheMiss, LLMClient

# 모델이 최종 답을 낼 때 부르는 함수. 도구가 아니라 에이전트 루프를 끝내는 신호이다
ANSWER_SPEC = {
    "type": "function",
    "function": {
        "name": "answer",
        "description": "최종 답을 낸다. 근거가 없으면 abstained를 true로 한다.",
        "parameters": {
            "type": "object",
            "properties": {
                "final_value": {"type": ["number", "string", "null"],
                                "description": "질문이 요구한 단위의 숫자만(쉼표·단위 없이) 또는 짧은 문자열. 근거가 없으면 null"},
                "answer_text": {"type": "string", "description": "근거를 든 한두 문장 설명"},
                "citations": {"type": "array", "items": {"type": "string"},
                              "description": "근거가 된 chunk_id와 row_id 목록"},
                "abstained": {"type": "boolean", "description": "근거가 없어 답을 보류하면 true"},
            },
            "required": ["final_value", "answer_text", "citations", "abstained"],
        },
    },
}

KB_INPUTS = ["chunks.jsonl", "index/tfidf.joblib", "policy_table.csv", "table_schema.json"]
NUM_RE = re.compile(r"^-?\d+(\.\d+)?$")


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read_questions(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                out.append({"question_id": q["question_id"], "question": q["question"]})
    return out


def normalize_value(v):
    """숫자 모양의 문자열("33,000")은 숫자로 바꾸고, 빈 값은 None으로 둔다."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    s = str(v).strip()
    if s == "" or s.lower() in ("null", "none"):
        return None
    t = s.replace(",", "")
    if NUM_RE.match(t):
        return float(t) if "." in t else int(t)
    return s


def make_answer(final_value, answer_text, citations, abstained):
    """answer 스팬 값의 일관성: 값이 없으면 보류, 보류하면 값과 인용을 비운다."""
    value = normalize_value(final_value)
    if isinstance(citations, str):
        citations = [c.strip() for c in re.split(r"[,\s]+", citations) if c.strip()]
    citations = [str(c) for c in (citations or [])]
    abstained = bool(abstained) or value is None
    if abstained:
        value, citations = None, []
    return {"final_value": value, "answer_text": str(answer_text or ""), "citations": citations, "abstained": abstained}


def parse_json_text(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


class Trace:
    def __init__(self, question_id, trace_id):
        self.question_id, self.trace_id, self.spans = question_id, trace_id, []

    def add(self, kind, started_at, duration_ms, **fields):
        span = {"trace_id": self.trace_id, "question_id": self.question_id, "step": len(self.spans) + 1,
                "kind": kind, "started_at": started_at, "duration_ms": round(duration_ms, 1)}
        span.update(fields)
        self.spans.append(span)
        return span

    def write(self, path):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for s in self.spans:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")


def trace_result(name, out):
    """실행 기록의 result: 검색은 chunk_id 목록, 표 조회는 row_id 목록, 계산은 계산 결과."""
    r = out.get("result")
    if r is None:
        return None
    if name == "search_docs":
        return [x["chunk_id"] for x in r]
    if name == "query_table":
        return [x["row_id"] for x in r]
    return r


def model_span(trace, t0, res, prompt_version, requested):
    msg = res["message"]
    trace.add("model_call", t0, res["duration_ms"],
              prompt_version=prompt_version, prompt_sha256=res["prompt_sha256"],
              model=res["model"], model_version=res["model_version"], params=res["params"],
              cache_hit=res["cache_hit"],
              response_text=msg.get("content", "") or json.dumps(msg.get("tool_calls", []), ensure_ascii=False),
              requested=requested)


def run_agent(q, llm, tools, prompt, prompt_version, max_steps, trace, column_docs=False, reask=None):
    """column_docs: 도구 설명에 열 설명을 넣을지(조치 A1). reask: 글로 답했을 때 보낼 재제출 요청 문구(조치 B1)."""
    trace.add("question", now_iso(), 0.0, text=q["question"])
    specs = tc.tool_specs_for_model(tools.table_columns, tools.column_docs() if column_docs else None) + [ANSWER_SPEC]
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": q["question"]}]

    for i in range(max_steps):
        started = now_iso()
        res = llm.chat(messages, tools=specs)
        msg = res["message"]
        calls = msg.get("tool_calls") or []
        names = [c.get("function", {}).get("name", "") for c in calls]
        model_span(trace, started, res, prompt_version, ",".join(names) if calls else "answer")
        messages.append(msg)

        if not calls and reask and i < max_steps - 1:
            # 도구 요청 없이 글로 답함: 호출 횟수가 남았으면 answer 도구로 다시 제출하라고 요청한다
            messages.append({"role": "user", "content": reask})
            continue
        if not calls:  # 마지막 호출까지 글로 답함: 글 속 JSON을 읽어 보고, 값이 없으면 보류
            obj = parse_json_text(msg.get("content", "")) or {}
            ans = make_answer(obj.get("final_value"), obj.get("answer_text") or msg.get("content", ""),
                              obj.get("citations"), obj.get("abstained"))
            trace.add("answer", now_iso(), 0.0, **ans)
            return ans

        for call, name in zip(calls, names):
            args = call.get("function", {}).get("arguments", {})
            if isinstance(args, str):
                args = parse_json_text(args) or {}
            if name == "answer":
                ans = make_answer(args.get("final_value"), args.get("answer_text"),
                                  args.get("citations"), args.get("abstained"))
                trace.add("answer", now_iso(), 0.0, **ans)
                return ans
            ts, c0 = now_iso(), time.perf_counter()
            out = tools.call(name, args)
            trace.add("tool_call", ts, (time.perf_counter() - c0) * 1000,
                      tool=name, args=args, result=trace_result(name, out), error=out.get("error"))
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(out, ensure_ascii=False)})

    # max_steps번 호출 뒤에도 answer가 없으면 보류로 끝낸다
    ans = make_answer(None, f"max_steps({max_steps}) 도달", [], True)
    trace.add("answer", now_iso(), 0.0, **ans)
    return ans


def run_baseline(q, llm, prompt, prompt_version, trace):
    trace.add("question", now_iso(), 0.0, text=q["question"])
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": q["question"]}]
    started = now_iso()
    res = llm.chat(messages, fmt="json")
    model_span(trace, started, res, prompt_version, "answer")
    obj = parse_json_text(res["message"].get("content", "")) or {}
    ans = make_answer(obj.get("final_value"), obj.get("answer_text"), [], obj.get("abstained"))
    trace.add("answer", now_iso(), 0.0, **ans)
    return ans


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--questions", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--mode", choices=["agent", "baseline"], default="agent")
    p.add_argument("--cache-dir")
    args = p.parse_args(argv)
    if Path(args.questions).name.startswith("gold_"):
        p.error("질문 파일(questions_*.jsonl)을 주어야 한다. 정답 파일은 읽지 않는다")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cache_dir = args.cache_dir or cfg.get("cache_dir", "outputs/llm_cache")
    pcfg = cfg["prompts"][args.mode]
    prompt = Path(pcfg["path"]).read_text(encoding="utf-8")
    reask = Path(pcfg["reask_path"]).read_text(encoding="utf-8").strip() if pcfg.get("reask_path") else None
    llm = LLMClient(cfg, cache_dir, replay=args.replay)

    tools = None
    inputs = [args.config, args.questions, pcfg["path"]] + ([pcfg["reask_path"]] if reask else [])
    if args.mode == "agent":
        from agent.tools import Tools
        tools = Tools(cfg["kb_dir"], cfg["search"]["k"])
        inputs += [f"{cfg['kb_dir']}/{x}" for x in KB_INPUTS]
    if args.replay:
        inputs.append(cache_dir)

    out_dir = Path(args.output)
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    questions = read_questions(args.questions)
    outputs = [(out_dir / "answers.jsonl").as_posix()]

    print(f"mode={args.mode} replay={args.replay} questions={len(questions)} model={cfg['model']['name']}", flush=True)
    code = 0
    with open(out_dir / "answers.jsonl", "w", encoding="utf-8", newline="\n") as af:
        for i, q in enumerate(questions, start=1):
            qid = q["question_id"]
            trace_id = hashlib.sha256(f"{args.mode}|{pcfg['version']}|{qid}".encode()).hexdigest()[:16]
            trace = Trace(qid, trace_id)
            t0 = time.perf_counter()
            try:
                if args.mode == "agent":
                    ans = run_agent(q, llm, tools, prompt, pcfg["version"], cfg["max_steps"], trace,
                                    column_docs=cfg.get("tool_column_docs", False), reask=reask)
                else:
                    ans = run_baseline(q, llm, prompt, pcfg["version"], trace)
            except CacheMiss as e:
                print(f"[CacheMiss] question_id={qid} prompt_sha256={e.prompt_sha256}", flush=True)
                code = 2
                break
            tpath = trace_dir / f"{qid}.jsonl"
            trace.write(tpath)
            outputs.append(tpath.as_posix())
            af.write(json.dumps({"question_id": qid, **ans}, ensure_ascii=False) + "\n")
            af.flush()
            n_calls = sum(s["kind"] == "model_call" for s in trace.spans)
            hits = sum(s.get("cache_hit", False) for s in trace.spans)
            print(f"[{i}/{len(questions)}] {qid} calls={n_calls} cache_hit={hits} "
                  f"value={ans['final_value']} abstained={ans['abstained']} {time.perf_counter() - t0:.1f}s", flush=True)

    outputs.append((out_dir / "run_args_agent.json").as_posix())
    run_args = {"command": "python -m agent.run " + " ".join(argv if argv is not None else sys.argv[1:]),
                "config": args.config, "inputs": inputs, "outputs": outputs}
    (out_dir / "run_args_agent.json").write_text(json.dumps(run_args, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8", newline="\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
