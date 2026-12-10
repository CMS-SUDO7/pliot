"""실행 기록을 스팬마다 한 줄로 출력한다.

python -m agent.trace_view --trace outputs/dry_run/traces/<question_id>.jsonl

한 줄: step, kind, 도구 이름 또는 요청, 오류, 결과 요약
"""
import argparse
import json
import sys


def short(v, n=90):
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


def summarize(span):
    kind = span["kind"]
    if kind == "question":
        return "-", "-", short(span.get("text", ""))
    if kind == "model_call":
        cache = "cache" if span.get("cache_hit") else "new"
        return span.get("requested", ""), "-", f"{cache} {span.get('prompt_version')} sha={span.get('prompt_sha256', '')[:10]}"
    if kind == "tool_call":
        return span.get("tool", ""), span.get("error") or "-", f"args={short(span.get('args'), 60)} -> {short(span.get('result'), 70)}"
    if kind == "answer":
        what = "abstained" if span.get("abstained") else f"value={span.get('final_value')}"
        return "answer", "-", f"{what} citations={span.get('citations')}"
    return "-", "-", short(span)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--trace", required=True)
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with open(args.trace, encoding="utf-8") as f:
        spans = [json.loads(line) for line in f if line.strip()]
    print(f"{'step':>4}  {'kind':<10}  {'tool/request':<22}  {'error':<14}  summary")
    for s in spans:
        name, err, summary = summarize(s)
        print(f"{s['step']:>4}  {s['kind']:<10}  {name:<22}  {err:<14}  {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
