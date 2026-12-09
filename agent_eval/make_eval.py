"""평가셋 작업지(docs/eval_worksheet.csv)를 평가셋 파일로 바꾸고 해시를 기록한다.

python -m agent_eval.make_eval --config configs/eval.yaml

- data/eval/questions_<split>.jsonl : question_id, question
- data/eval/gold_<split>.jsonl      : question_id, qtype, expected, tol, evidence_ids, calc_spec, abstain_expected
- data/eval/manifest.json           : 위 6개 파일의 SHA-256 (파일 경로를 키로 하는 사전)

eval 정답은 동결 대상이다. manifest.json이 이미 있고 gold_eval.jsonl 내용이 바뀌면
덮어쓰지 않고 멈춘다(--force로만 다시 쓸 수 있으나, 동결 뒤에는 쓰지 않는다).
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

from agent_eval.gold import write_jsonl

NUM_RE = re.compile(r"^-?\d+(\.\d+)?$")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_value(s):
    """숫자 모양이면 숫자(int 또는 float), 아니면 짧은 문자열로 둔다."""
    s = s.strip()
    if NUM_RE.match(s):
        return float(s) if "." in s else int(s)
    return s


def convert(row, calc_qtypes):
    qtype = row["qtype"]
    expected = [parse_value(x) for x in row["expected"].split(";") if x.strip()]
    calc_spec = None
    if qtype in calc_qtypes:
        calc_spec = {"op": row["calc_op"].strip(),
                     "row_ids": row["calc_row_ids"].split(),
                     "column": row["calc_column"].strip()}
    question = {"question_id": row["question_id"], "question": row["question"].strip()}
    gold = {"question_id": row["question_id"],
            "qtype": qtype,
            "expected": expected,
            "tol": float(row["tol"]),
            "evidence_ids": row["evidence_ids"].split(),
            "calc_spec": calc_spec,
            "abstain_expected": qtype == "no_evidence"}
    return question, gold


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--force", action="store_true", help="동결된 eval 정답이 달라져도 다시 씀")
    args = p.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    eval_dir = Path(cfg["eval_dir"])

    with open(cfg["worksheet"], encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    by_split = {s: ([], []) for s in cfg["splits"]}
    for row in rows:
        q, g = convert(row, cfg["calc_qtypes"])
        by_split[row["split"]][0].append(q)
        by_split[row["split"]][1].append(g)

    manifest_path = eval_dir / "manifest.json"
    frozen = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    gold_eval_key = (eval_dir / "gold_eval.jsonl").as_posix()

    # 동결 확인: 어떤 파일도 쓰기 전에 eval 정답이 동결 값과 같은지 본다
    if gold_eval_key in frozen and not args.force:
        tmp = eval_dir / "gold_eval.jsonl.tmp"
        write_jsonl(tmp, by_split["eval"][1])
        same = sha256_file(tmp) == frozen[gold_eval_key]
        tmp.unlink()
        if not same:
            print(f"[Stop] {gold_eval_key}는 동결됨. 작업지의 eval 정답이 바뀌었으므로 아무 파일도 쓰지 않음")
            return 1

    paths = []
    for split, (questions, golds) in by_split.items():
        qp, gp = eval_dir / f"questions_{split}.jsonl", eval_dir / f"gold_{split}.jsonl"
        write_jsonl(qp, questions)
        write_jsonl(gp, golds)
        paths += [qp, gp]
        print(f"{split}: questions={len(questions)} -> {qp.as_posix()}, {gp.as_posix()}")

    manifest = {pth.as_posix(): sha256_file(pth) for pth in sorted(paths, key=lambda x: x.as_posix())}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"manifest: {manifest_path.as_posix()} (gold_eval sha256={manifest[gold_eval_key]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
