"""개선 전후를 비교해 compare_summary.json을 만든다 (실행_평가_규격.md 7절).

python -m rca.compare --before outputs/eval_before --after outputs/eval_after --fixlog outputs/rca/fix_log.csv --output outputs/rca

읽는 파일: <before>/eval_metrics.json, failures.csv, answers.jsonl, eval_run_before.json
          <after>/eval_metrics.json, failures.csv
          <output>/failure_analysis.csv(split=eval 행이 개선 전), <output>/failure_analysis_after.csv(개선 후)
          fix_log.csv
passed = 게이트 rca_coverage와 comparison_valid의 논리곱
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

DEFAULT_CAUSES = ["검색", "추론", "계산", "프롬프트", "도구 정의"]
METRIC_KEYS = ("answer_accuracy", "groundedness", "calc_accuracy")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def count_causes(rows, causes):
    counts = {c: 0 for c in causes}
    for r in rows:
        c = r.get("root_cause", "").strip()
        counts[c] = counts.get(c, 0) + 1
    return counts


def side(run_dir, analysis_rows, causes):
    m = read_json(Path(run_dir) / "eval_metrics.json")
    out = {k: m["overall"].get(k) for k in METRIC_KEYS}
    out["by_qtype"] = m["by_qtype"]
    out["failures_by_cause"] = count_causes(analysis_rows, causes)
    return out, m


def wrong_set(run_dir):
    """failures.csv에서 wrong_answer 표시가 붙은 질문 (정답률 기준으로 틀린 질문)."""
    return {r["question_id"] for r in read_csv(Path(run_dir) / "failures.csv") if "wrong_answer" in r["flags"].split(";")}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m rca.compare")
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--fixlog", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default="configs/rca.yaml", help="root_cause 값 목록을 읽을 설정")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    causes = DEFAULT_CAUSES
    if Path(args.config).exists():
        causes = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")).get("root_causes", causes)

    out_dir = Path(args.output)
    fa_before = [r for r in read_csv(out_dir / "failure_analysis.csv") if r["split"] == "eval"]
    after_path = out_dir / "failure_analysis_after.csv"
    fa_after = read_csv(after_path) if after_path.exists() else []

    before, m_before = side(args.before, fa_before, causes)
    after, m_after = side(args.after, fa_after, causes)

    # 회귀: 개선 전에 맞고 개선 후에 틀린 질문
    qids = [json.loads(line)["question_id"] for line in open(Path(args.before) / "answers.jsonl", encoding="utf-8") if line.strip()]
    wb, wa = wrong_set(args.before), wrong_set(args.after)
    regressions = [q for q in qids if q not in wb and q in wa]

    # 게이트 1 rca_coverage: 개선 전 eval의 틀린 질문(failures.csv의 모든 행)이 모두 분류됨
    failed_before = {r["question_id"] for r in read_csv(Path(args.before) / "failures.csv")}
    classified = {r["question_id"] for r in fa_before}
    missing = sorted(failed_before - classified)
    rca_cov = {"passed": not missing, "failed_questions": len(failed_before),
               "classified": len(failed_before & classified), "missing": missing}

    # 게이트 2 comparison_valid: 정답 해시가 개선 전 기록과 같고, 원인 5개가 0건까지 모두 키로 있음
    recorded = read_json(Path(args.before) / "eval_run_before.json")["gold_sha256"]
    hash_ok = m_before["gold_sha256"] == recorded and m_after["gold_sha256"] == recorded
    keys_ok = all(set(causes) <= set(s["failures_by_cause"]) for s in (before, after))
    after_failed = {r["question_id"] for r in read_csv(Path(args.after) / "failures.csv")}
    after_classified = {r["question_id"] for r in fa_after}
    cmp_valid = {"passed": hash_ok and keys_ok,
                 "recorded_gold_sha256": recorded,
                 "before_gold_sha256": m_before["gold_sha256"],
                 "after_gold_sha256": m_after["gold_sha256"],
                 "all_cause_keys": keys_ok,
                 "after_failures_classified": f"{len(after_failed & after_classified)}/{len(after_failed)}"}

    # 보고 항목
    fixed_causes = []
    for r in read_csv(args.fixlog):
        if r["root_cause"] not in fixed_causes:
            fixed_causes.append(r["root_cause"])
    reduced = [c for c in fixed_causes if after["failures_by_cause"].get(c, 0) < before["failures_by_cause"].get(c, 0)]
    improvement = {"accuracy_not_lower": (after["answer_accuracy"] or 0) >= (before["answer_accuracy"] or 0),
                   "reduced_causes": reduced}

    summary = {"before": before, "after": after, "regressions": regressions,
               "gates": {"rca_coverage": rca_cov, "comparison_valid": cmp_valid},
               "improvement": improvement,
               "passed": rca_cov["passed"] and cmp_valid["passed"],
               "computed_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "compare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8", newline="\n")

    print(f"answer_accuracy before={before['answer_accuracy']} after={after['answer_accuracy']}")
    print(f"failures_by_cause before={before['failures_by_cause']}")
    print(f"failures_by_cause after ={after['failures_by_cause']}")
    print(f"regressions={regressions}")
    print(f"rca_coverage={rca_cov['passed']} comparison_valid={cmp_valid['passed']} "
          f"(after 분류 {cmp_valid['after_failures_classified']})")
    print(f"improvement={improvement}")
    print(f"passed={summary['passed']}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
