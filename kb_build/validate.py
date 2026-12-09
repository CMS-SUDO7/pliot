"""지식 베이스를 검증한다 (자료_평가셋_규격.md 3절의 8개 항목).

python -m kb_build.validate --config configs/kb.yaml
python -m kb_build.validate --config configs/kb.yaml --input data/kb/invalid_cases

검사 항목마다 [Pass] 또는 [Fail]로 시작하는 줄을 출력하고, 모두 통과하면
종료 코드 0으로 끝난다. 출력과 종료 코드(마지막 줄 exit=<코드>)는 로그 파일에도 쓴다.
기본 로그: outputs/kb_validate.log (오류 데이터는 outputs/kb_validate_invalid.log)
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

from kb_build.build import hashed_files, sha256_file

SOURCE_FIELDS = ("source_url", "license", "retrieved_at")
MIN_DOCUMENTS = 8
MIN_TABLE_ROWS = 100
MIN_NUMERIC_COLUMNS = 3
NUMERIC_TYPES = ("integer", "number")


def is_number(v):
    try:
        float(str(v).replace(",", ""))
        return str(v).strip() != ""
    except ValueError:
        return False


def validate(kb_dir):
    kb = Path(kb_dir)
    results = []  # (passed, name, detail)

    def check(ok, name, detail=""):
        results.append((bool(ok), name, detail))

    # 1) 청크 읽힘
    chunks, bad_lines = [], []
    try:
        with open(kb / "chunks.jsonl", encoding="utf-8") as f:
            for n, line in enumerate(f, start=1):
                try:
                    chunks.append(json.loads(line))
                except json.JSONDecodeError:
                    bad_lines.append(n)
        check(chunks and not bad_lines, "청크 읽힘", f"읽은 청크 {len(chunks)}개, 읽지 못한 줄 {bad_lines[:5]}")
    except FileNotFoundError:
        check(False, "청크 읽힘", "chunks.jsonl 없음")

    # 2) 출처 필드가 비어 있지 않음
    missing = [c.get("chunk_id", "?") for c in chunks if any(not str(c.get(k, "")).strip() for k in SOURCE_FIELDS)]
    check(not missing, "청크 출처 필드(source_url, license, retrieved_at) 비어 있지 않음",
          f"빈 출처 필드 청크 {len(missing)}개 {missing[:5]}")

    # 3) chunk_id 고유성
    dup = [k for k, v in Counter(c.get("chunk_id") for c in chunks).items() if v > 1]
    check(not dup, "chunk_id 고유성", f"중복 {len(dup)}개 {dup[:5]}")

    # 4) 문서 수 8 이상
    with open(kb / "documents.csv", encoding="utf-8") as f:
        docs = list(csv.DictReader(f))
    n_docs = len({d["doc_id"] for d in docs})
    check(n_docs >= MIN_DOCUMENTS, f"문서 수 {MIN_DOCUMENTS} 이상", f"documents={n_docs}")

    # 5) 표 행 수 100 이상과 숫자 열 3개 이상
    schema = json.loads((kb / "table_schema.json").read_text(encoding="utf-8"))["columns"]
    numeric_cols = [c["name"] for c in schema if c["type"] in NUMERIC_TYPES]
    with open(kb / "policy_table.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) >= MIN_TABLE_ROWS and len(numeric_cols) >= MIN_NUMERIC_COLUMNS,
          f"표 행 수 {MIN_TABLE_ROWS} 이상과 숫자 열 {MIN_NUMERIC_COLUMNS}개 이상",
          f"table_rows={len(rows)} numeric_columns={len(numeric_cols)}")

    # 6) row_id 고유성
    dup_rows = [k for k, v in Counter(r["row_id"] for r in rows).items() if v > 1]
    check(not dup_rows, "row_id 고유성", f"중복 {len(dup_rows)}개 {dup_rows[:5]}")

    # 7) 숫자 열의 모든 값이 숫자로 변환됨
    bad_vals = [(r["row_id"], c, r[c]) for r in rows for c in numeric_cols if not is_number(r[c])]
    check(not bad_vals, "숫자 열의 모든 값이 숫자로 변환됨", f"변환 실패 {len(bad_vals)}개 {bad_vals[:5]}")

    # 8) manifest.json 에 기록한 SHA-256 일치
    manifest = json.loads((kb / "manifest.json").read_text(encoding="utf-8"))
    recorded = manifest.get("files", {})
    actual = {rel: sha256_file(kb / rel) for rel in hashed_files(kb)}
    mismatch = sorted(k for k in set(recorded) | set(actual) if recorded.get(k) != actual.get(k))
    check(not mismatch, "manifest.json에 기록한 SHA-256 일치", f"불일치 {mismatch}")

    counts = f"documents={n_docs} chunks={len(chunks)} table_rows={len(rows)} numeric_columns={len(numeric_cols)}"
    return results, counts


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--input", help="검증할 폴더. 기본값은 설정 파일의 kb_dir")
    p.add_argument("--log", help="로그 파일 경로")
    args = p.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    kb_dir = args.input or cfg["kb_dir"]
    log = Path(args.log or ("outputs/kb_validate_invalid.log" if args.input else "outputs/kb_validate.log"))

    cmd = "python -m kb_build.validate " + " ".join(argv if argv is not None else sys.argv[1:])
    lines = [f"$ {cmd}", f"input={kb_dir}"]
    results, counts = validate(kb_dir)
    lines.append(counts)
    for ok, name, detail in results:
        lines.append(f"[{'Pass' if ok else 'Fail'}] {name} ({detail})")
    code = 0 if all(ok for ok, _, _ in results) else 1
    lines.append(f"exit={code}")

    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text, encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
