"""평가셋 파일을 읽고, 정답과 값을 비교하는 공용 함수.

check_gold(평가셋 검증)와 agent_eval(실행 결과 평가)이 같은 규칙을 쓰도록 한곳에 둔다.
"""
import csv
import json
import re
from pathlib import Path

CALC_OPS = ("sum", "mean", "diff", "ratio", "pct_change")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_table(kb_dir):
    with open(Path(kb_dir) / "policy_table.csv", encoding="utf-8") as f:
        return {r["row_id"]: r for r in csv.DictReader(f)}


def reference_value(calc_spec, table):
    """calc_spec(op, row_ids, column)으로 표에서 참조값을 다시 계산한다.

    diff = 첫째 - 둘째, ratio = 첫째 / 둘째, pct_change = (둘째 - 첫째) / 첫째 * 100
    """
    op, row_ids, col = calc_spec["op"], calc_spec["row_ids"], calc_spec["column"]
    if op not in CALC_OPS:
        raise ValueError(f"알 수 없는 op {op}")
    vals = [float(table[r][col]) for r in row_ids]
    if op == "sum":
        return sum(vals)
    if op == "mean":
        return sum(vals) / len(vals)
    if len(vals) != 2:
        raise ValueError(f"{op}는 값 2개가 필요함")
    a, b = vals
    if op == "diff":
        return a - b
    if op == "ratio":
        return a / b
    return (b - a) / a * 100


def _norm_text(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def value_matches(value, expected, tol, zero_abs_tol=0.01):
    """value가 expected 목록의 값 하나와 같은지 본다.

    숫자: 상대 오차 tol 이내(expected가 0이면 절대 오차 zero_abs_tol 이내)
    문자열: 공백을 정리한 뒤 일치
    """
    if value is None:
        return False
    for e in expected:
        if is_number(e):
            try:
                v = float(value)
            except (TypeError, ValueError):
                continue
            if e == 0:
                if abs(v) <= zero_abs_tol:
                    return True
            elif abs(v - e) / abs(e) <= tol:
                return True
        elif _norm_text(value) == _norm_text(e):
            return True
    return False
