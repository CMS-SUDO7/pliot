"""실행 결과를 정답과 비교해 평가한다 (요구사항 6, 실행_평가_규격.md 5절).

python -m agent_eval --config configs/eval.yaml --run outputs/dev_before --gold data/eval/gold_dev.jsonl --output outputs/dev_before
  --record-run   개선 전 eval 평가에서 정답을 읽기 전에 <output>/eval_run_before.json을 쓴다

모델과 네트워크를 쓰지 않고 answers.jsonl, traces/, 정답 파일, 지식 베이스 파일만 읽는다.
출력: eval_metrics.json, failures.csv, run_args_eval.json
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from agent_eval.gold import load_table, read_jsonl, reference_value, value_matches

SPAN_COMMON = {"trace_id", "question_id", "step", "kind", "started_at", "duration_ms"}
SPAN_KEYS = {
    "question": {"text"},
    "model_call": {"prompt_version", "prompt_sha256", "model", "params", "cache_hit", "response_text", "requested"},
    "tool_call": {"tool", "args", "result", "error"},
    "answer": {"final_value", "answer_text", "citations", "abstained"},
}
ANSWER_FIELDS = ("final_value", "answer_text", "citations", "abstained")
FLAG_ORDER = ("wrong_answer", "not_grounded", "trace_incomplete", "citation_invalid", "calc_mismatch")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def git_dirty(paths):
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *paths], capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except Exception:
        return None


# ------------------------------------------------------------------ 개선 전 기록
def record_run(run_dir, gold_path, output_dir, eval_cfg):
    """eval 정답을 읽지 않고, 동결 때 manifest에 적은 정답 해시를 옮겨 적는다."""
    run_args = json.loads((Path(run_dir) / "run_args_agent.json").read_text(encoding="utf-8"))
    agent_cfg_path = run_args["config"]
    agent_cfg = yaml.safe_load(Path(agent_cfg_path).read_text(encoding="utf-8"))
    prompt_path = agent_cfg["prompts"]["agent"]["path"]
    manifest = json.loads((Path(eval_cfg["eval_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    gold_key = Path(gold_path).as_posix()
    record = {"code_commit": git_head(),
              "config_sha256": sha256_file(agent_cfg_path),
              "prompt_sha256": sha256_file(prompt_path),
              "gold_sha256": manifest[gold_key],
              "recorded_at": utc_now()}
    out = Path(output_dir) / "eval_run_before.json"
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    dirty = git_dirty(["agent", agent_cfg_path, prompt_path])
    if dirty:
        print("[Warn] 에이전트 코드·설정·프롬프트에 커밋하지 않은 변경이 있다", flush=True)
    return out


# ------------------------------------------------------------------ 실행 기록 검사
def trace_problems(spans, qid, answer):
    """요구사항 5의 스팬 규칙을 어긴 내용을 돌려준다. 빈 목록이면 완전한 기록."""
    probs = []
    if not spans:
        return ["스팬 없음"]
    if [s.get("step") for s in spans] != list(range(1, len(spans) + 1)):
        probs.append("step이 1부터 연속이 아님")
    if spans[0].get("kind") != "question":
        probs.append("첫 스팬이 question이 아님")
    if spans[-1].get("kind") != "answer":
        probs.append("끝 스팬이 answer가 아님")
    if sum(s.get("kind") == "answer" for s in spans) != 1:
        probs.append("answer 스팬이 하나가 아님")
    if len({s.get("trace_id") for s in spans}) != 1:
        probs.append("trace_id가 여러 개")
    for s in spans:
        kind = s.get("kind")
        if kind not in SPAN_KEYS:
            probs.append(f"step {s.get('step')}: 알 수 없는 kind {kind}")
            continue
        miss = (SPAN_COMMON | SPAN_KEYS[kind]) - set(s)
        if miss:
            probs.append(f"step {s.get('step')}: 키 누락 {sorted(miss)}")
        if s.get("question_id") != qid:
            probs.append(f"step {s.get('step')}: question_id 불일치")
        if kind == "tool_call" and s.get("tool") in ("search_docs", "query_table") and s.get("result") is not None:
            if not (isinstance(s["result"], list) and all(isinstance(x, str) for x in s["result"])):
                probs.append(f"step {s.get('step')}: 검색·조회 result가 ID 목록이 아님")
    last = spans[-1]
    if answer is not None and last.get("kind") == "answer":
        if any(last.get(k) != answer.get(k) for k in ANSWER_FIELDS):
            probs.append("answer 스팬과 answers.jsonl이 다름")
    return probs


def retrieved_ids(spans):
    """같은 실행 기록의 검색 결과(chunk_id)와 표 조회 결과(row_id)."""
    ids = set()
    for s in spans:
        if s.get("kind") == "tool_call" and s.get("tool") in ("search_docs", "query_table") and isinstance(s.get("result"), list):
            ids |= set(s["result"])
    return ids


def last_calc_value(spans):
    for s in reversed(spans):
        if s.get("kind") == "tool_call" and s.get("tool") == "calculate":
            r = s.get("result")
            return r.get("value") if isinstance(r, dict) else None, True
    return None, False


def ratio(num, den):
    return round(num / den, 4) if den else 0.0


# ------------------------------------------------------------------ 평가
def evaluate(run_dir, gold_path, kb_dir, cfg):
    run = Path(run_dir)
    golds = read_jsonl(gold_path)
    answers = {a["question_id"]: a for a in read_jsonl(run / "answers.jsonl")} if (run / "answers.jsonl").exists() else {}
    chunk_pages = {c["chunk_id"]: set(c["pages"]) for c in read_jsonl(Path(kb_dir) / "chunks.jsonl")}
    table = load_table(kb_dir)
    calc_qtypes, zero_abs = cfg["calc_qtypes"], cfg["zero_abs_tol"]

    rows, trace_files = [], []
    n_citations = n_bad_citations = 0
    for g in golds:
        qid, qtype = g["question_id"], g["qtype"]
        a = answers.get(qid)
        tpath = run / "traces" / f"{qid}.jsonl"
        spans = read_jsonl(tpath) if tpath.exists() else []
        if tpath.exists():
            trace_files.append(tpath.as_posix())
        flags = set()

        # 실행 기록 완전성
        tprobs = trace_problems(spans, qid, a) if a is not None else ["answers.jsonl에 없음"]
        trace_ok = not tprobs

        # 정답률
        if a is None:
            correct = False
        elif g["abstain_expected"]:
            correct = bool(a["abstained"])
        else:
            correct = (not a["abstained"]) and value_matches(a["final_value"], g["expected"], g["tol"], zero_abs)

        # 인용 유효성과 근거 충실성
        seen = retrieved_ids(spans)
        cites = list(a["citations"]) if a else []
        bad_cites = [c for c in cites if c not in seen]
        n_citations += len(cites)
        n_bad_citations += len(bad_cites)
        if a is None:
            grounded = False
        elif a["abstained"]:
            grounded = not cites
        else:
            evid = set(g["evidence_ids"])
            hit = any((c in evid) or (chunk_pages.get(c, set()) & evid) for c in cites)
            grounded = bool(cites) and not bad_cites and hit

        # 계산 정확도 (계산 유형만)
        calc_ok = None
        if qtype in calc_qtypes:
            ref = reference_value(g["calc_spec"], table)
            value, called = last_calc_value(spans)
            calc_ok = called and value is not None and value_matches(value, [ref], g["tol"], zero_abs)

        if not correct:
            flags.add("wrong_answer")
        if not grounded:
            flags.add("not_grounded")
        if not trace_ok:
            flags.add("trace_incomplete")
        if bad_cites:
            flags.add("citation_invalid")
        if calc_ok is False:
            flags.add("calc_mismatch")

        rows.append({"question_id": qid, "qtype": qtype, "correct": correct, "grounded": grounded,
                     "trace_ok": trace_ok, "trace_problems": tprobs, "calc_ok": calc_ok,
                     "abstained": bool(a["abstained"]) if a else None, "flags": flags,
                     "answer_text": a["answer_text"] if a else ""})

    def summarize(rs, qtype=None):
        out = {"n": len(rs),
               "answer_accuracy": ratio(sum(r["correct"] for r in rs), len(rs)),
               "groundedness": ratio(sum(r["grounded"] for r in rs), len(rs))}
        calc = [r for r in rs if r["calc_ok"] is not None]
        if qtype is None or qtype in calc_qtypes:
            out["calc_accuracy"] = ratio(sum(bool(r["calc_ok"]) for r in calc), len(calc))
        noev = [r for r in rs if r["qtype"] == "no_evidence"]
        if qtype is None or qtype == "no_evidence":
            out["abstain_accuracy"] = ratio(sum(bool(r["abstained"]) for r in noev), len(noev))
        return out

    by_qtype = {t: summarize([r for r in rows if r["qtype"] == t], t)
                for t in cfg["qtypes"] if any(r["qtype"] == t for r in rows)}
    calc_rows = [r for r in rows if r["calc_ok"] is not None]
    n_trace_bad = sum(not r["trace_ok"] for r in rows)
    n_calc_bad = sum(not r["calc_ok"] for r in calc_rows)
    gates = [
        {"name": "trace_complete", "count": n_trace_bad, "value": ratio(n_trace_bad, len(rows)), "threshold": 0},
        {"name": "citation_valid", "count": n_bad_citations, "value": ratio(n_bad_citations, n_citations), "threshold": 0},
        {"name": "calc_tool_match", "count": n_calc_bad, "value": ratio(n_calc_bad, len(calc_rows)), "threshold": 0},
    ]
    for gate in gates:
        gate["passed"] = gate["count"] <= gate["threshold"]

    metrics = {"by_qtype": by_qtype,
               "overall": summarize(rows),
               "gates": gates,
               "gold_sha256": sha256_file(gold_path),
               "passed": all(gt["passed"] for gt in gates),
               "computed_at": utc_now()}
    return metrics, rows, trace_files


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m agent_eval")
    p.add_argument("--config", required=True)
    p.add_argument("--run", required=True, help="agent.run 출력 폴더")
    p.add_argument("--gold", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--record-run", action="store_true", help="개선 전 eval: 정답을 읽기 전에 eval_run_before.json 기록")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    outputs = []

    if args.record_run:  # 정답 파일을 열기 전에 기록한다
        outputs.append(record_run(args.run, args.gold, out, cfg).as_posix())

    metrics, rows, trace_files = evaluate(args.run, args.gold, cfg["kb_dir"], cfg)

    (out / "eval_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    with open(out / "failures.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question_id", "qtype", "flags", "answer_text"])
        for r in rows:
            if r["flags"]:
                w.writerow([r["question_id"], r["qtype"], ";".join(x for x in FLAG_ORDER if x in r["flags"]),
                            " ".join(r["answer_text"].split())])
    outputs += [(out / "eval_metrics.json").as_posix(), (out / "failures.csv").as_posix(),
                (out / "run_args_eval.json").as_posix()]

    run = Path(args.run)
    inputs = [args.config, (run / "answers.jsonl").as_posix(), *trace_files, Path(args.gold).as_posix(),
              f"{cfg['kb_dir']}/chunks.jsonl", f"{cfg['kb_dir']}/policy_table.csv"]
    if args.record_run:
        inputs += [(run / "run_args_agent.json").as_posix(), f"{cfg['eval_dir']}/manifest.json"]
    run_args = {"command": "python -m agent_eval " + " ".join(argv if argv is not None else sys.argv[1:]),
                "config": args.config, "inputs": inputs, "outputs": outputs}
    (out / "run_args_eval.json").write_text(json.dumps(run_args, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8", newline="\n")

    o = metrics["overall"]
    print(f"run={args.run} n={o['n']} answer_accuracy={o['answer_accuracy']} groundedness={o['groundedness']} "
          f"calc_accuracy={o['calc_accuracy']} abstain_accuracy={o['abstain_accuracy']}")
    for t, m in metrics["by_qtype"].items():
        print(f"  {t:<14} " + " ".join(f"{k}={v}" for k, v in m.items()))
    for gt in metrics["gates"]:
        print(f"  gate {gt['name']:<16} count={gt['count']} value={gt['value']} passed={gt['passed']}")
    print(f"failures={sum(bool(r['flags']) for r in rows)} passed={metrics['passed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
