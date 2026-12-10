"""원인 분류 파일을 검사한다 (실행_평가_규격.md 6절의 5개 항목).

python -m rca.check --config configs/rca.yaml

검사 항목마다 [Pass] 또는 [Fail]로 시작하는 줄을 출력하고, 모두 통과하면 종료 코드 0으로 끝난다.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

COLUMNS = ["question_id", "split", "root_cause", "evidence_step", "explanation", "analyst"]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def module2_owner(readme):
    """README.md의 `모듈 2: <이름>` 줄에서 이름을 읽는다. 없으면 None(개인 진행)."""
    p = Path(readme)
    if not p.exists():
        return None
    m = re.search(r"모듈\s*2\s*[:：]\s*(.+)", p.read_text(encoding="utf-8"))
    return m.group(1).strip().strip("`*") if m else None


def check(cfg):
    causes = cfg["root_causes"]
    owner = module2_owner(cfg["readme"])
    results = []
    files_checked = []

    rows_all, failed, wrong_cols, missing_files = [], {}, [], []
    for a in cfg["analyses"]:
        path = Path(a["path"])
        failures = {}
        for split, run in a["runs"].items():
            fpath = Path(run) / "failures.csv"
            if fpath.exists():
                for r in read_csv(fpath):
                    failures[(r["question_id"], split)] = run
        if not path.exists():
            if a.get("required", True):
                missing_files.append(path.as_posix())
            continue
        files_checked.append(path.as_posix())
        rows = read_csv(path)
        with open(path, encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), [])
        if header != COLUMNS:
            wrong_cols.append(f"{path.name}: {header}")
        for r in rows:
            r["_file"] = path.name
            r["_run"] = a["runs"].get(r.get("split", ""))
        rows_all += rows
        failed[path.name] = (failures, rows)

    # 1) 틀린 질문마다 분류 행이 정확히 하나
    bad = [f"파일 없음 {m}" for m in missing_files] + [f"열 이름 {w}" for w in wrong_cols]
    n_failed = 0
    for name, (failures, rows) in failed.items():
        n_failed += len(failures)
        cnt = Counter((r["question_id"], r["split"]) for r in rows)
        bad += [f"{name}:{q}({s}) 분류 {cnt.get((q, s), 0)}행" for (q, s) in failures if cnt.get((q, s), 0) != 1]
        bad += [f"{name}:{q}({s}) failures.csv에 없는 질문" for (q, s) in cnt if (q, s) not in failures]
    results.append((not bad, "틀린 질문마다 분류 행이 정확히 하나",
                    f"틀린 질문 {n_failed}개, 분류 행 {len(rows_all)}개, 문제 {len(bad)}건 {bad[:4]}"))

    # 2) root_cause가 5개 값 안
    bad = [f"{r['_file']}:{r['question_id']}={r.get('root_cause')}" for r in rows_all if r.get("root_cause", "").strip() not in causes]
    results.append((not bad and rows_all, f"root_cause가 {'/'.join(causes)} 가운데 하나", f"문제 {len(bad)}건 {bad[:4]}"))

    # 3) evidence_step이 실행 기록에 존재
    bad = []
    for r in rows_all:
        run = r["_run"]
        tpath = Path(run) / "traces" / f"{r['question_id']}.jsonl" if run else None
        steps = set()
        if tpath and tpath.exists():
            with open(tpath, encoding="utf-8") as f:
                steps = {json.loads(line)["step"] for line in f if line.strip()}
        try:
            ok = int(str(r.get("evidence_step", "")).strip()) in steps
        except ValueError:
            ok = False
        if not ok:
            bad.append(f"{r['_file']}:{r['question_id']} step={r.get('evidence_step')}")
    results.append((not bad and rows_all, "evidence_step이 실행 기록에 존재", f"문제 {len(bad)}건 {bad[:4]}"))

    # 4) explanation이 비어 있지 않음
    bad = [f"{r['_file']}:{r['question_id']}" for r in rows_all if not str(r.get("explanation", "")).strip()]
    results.append((not bad and rows_all, "explanation이 비어 있지 않음", f"빈 설명 {len(bad)}건 {bad[:4]}"))

    # 5) analyst가 README.md의 모듈 2 담당자와 다름
    empty = [f"{r['_file']}:{r['question_id']}" for r in rows_all if not str(r.get("analyst", "")).strip()]
    same = [f"{r['_file']}:{r['question_id']}" for r in rows_all if owner and r.get("analyst", "").strip() == owner]
    note = f"모듈 2 담당자={owner}" if owner else "README에 모듈 2 담당자 없음(개인 진행), 담당자 비교 생략"
    results.append((not empty and not same and rows_all, "analyst가 README.md의 모듈 2 담당자와 다름",
                    f"{note}, 빈 analyst {len(empty)}건, 담당자와 같음 {len(same)}건"))
    return results, files_checked


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m rca.check")
    p.add_argument("--config", required=True)
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    results, files = check(cfg)
    print(f"files={files}")
    for ok, name, detail in results:
        print(f"[{'Pass' if ok else 'Fail'}] {name} ({detail})")
    code = 0 if all(ok for ok, _, _ in results) else 1
    print(f"exit={code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
