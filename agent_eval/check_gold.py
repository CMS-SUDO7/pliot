"""평가셋을 검증한다 (자료_평가셋_규격.md 6절의 8개 항목).

python -m agent_eval.check_gold --config configs/eval.yaml

검사 항목마다 [Pass] 또는 [Fail]로 시작하는 줄을 출력하고, 모두 통과하면
종료 코드 0으로 끝난다. 출력과 종료 코드(마지막 줄 exit=<코드>)는 outputs/check_gold.log에도 쓴다.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

from agent_eval.gold import is_number, load_table, read_jsonl, reference_value, value_matches

PAGE_ID_RE = re.compile(r"^D\d{2}#p\d{3}$")
ROW_ID_RE = re.compile(r"^R\d{4}$")
GOLD_KEYS = {"question_id", "qtype", "expected", "tol", "evidence_ids", "calc_spec", "abstain_expected"}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_gold(cfg):
    eval_dir, kb_dir = Path(cfg["eval_dir"]), Path(cfg["kb_dir"])
    splits, qtypes, calc_qtypes = cfg["splits"], cfg["qtypes"], cfg["calc_qtypes"]
    max_tol, zero_abs = cfg["max_tol"], cfg["zero_abs_tol"]
    results = []

    def check(ok, name, detail=""):
        results.append((bool(ok), name, detail))

    questions = {s: read_jsonl(eval_dir / f"questions_{s}.jsonl") for s in splits}
    golds = {s: read_jsonl(eval_dir / f"gold_{s}.jsonl") for s in splits}
    all_gold = [g for s in splits for g in golds[s]]

    # 1) 질문과 정답의 question_id 짝 일치 (형식 <split>_q<세 자리>, 고유, 순서까지 같음)
    bad = []
    for s in splits:
        qids = [q["question_id"] for q in questions[s]]
        gids = [g["question_id"] for g in golds[s]]
        if qids != gids:
            bad.append(f"{s}: 질문 {len(qids)}개와 정답 {len(gids)}개의 ID가 다름 {sorted(set(qids) ^ set(gids))[:5]}")
        if len(set(qids)) != len(qids):
            bad.append(f"{s}: 중복 ID")
        bad += [f"{s}: 형식 오류 {i}" for i in qids if not re.fullmatch(rf"{s}_q\d{{3}}", i)]
        bad += [f"{s}: 질문 파일 키 {sorted(q)}" for q in questions[s] if set(q) != {"question_id", "question"}]
    check(not bad, "질문과 정답의 question_id 짝 일치", f"문제 {len(bad)}건 {bad[:3]}")

    # 2) qtype 값 (5가지 가운데 하나, 정답 키와 tol 범위 포함)
    bad = []
    for g in all_gold:
        if g.get("qtype") not in qtypes:
            bad.append(f"{g['question_id']}: qtype={g.get('qtype')}")
        if set(g) != GOLD_KEYS:
            bad.append(f"{g['question_id']}: 키 {sorted(set(g) ^ GOLD_KEYS)}")
        if not (is_number(g.get("tol")) and 0 <= g["tol"] <= max_tol):
            bad.append(f"{g['question_id']}: tol={g.get('tol')}")
    check(not bad, f"qtype 값 (정답 키 7개, tol 0 이상 {max_tol} 이하)", f"문제 {len(bad)}건 {bad[:3]}")

    # 3) 분할별 유형별 수량
    counts, bad = {}, []
    for s in splits:
        c = Counter(g["qtype"] for g in golds[s])
        counts[s] = dict(c)
        need = cfg["per_qtype"][s]
        bad += [f"{s}/{t}={c.get(t, 0)}(필요 {need})" for t in qtypes if c.get(t, 0) != need]
    detail = " ".join(f"{s}={sum(counts[s].values())}" for s in splits)
    check(not bad, "분할별 유형별 수량", f"{detail} 문제 {bad[:3]}")

    # 4) evidence_ids의 쪽 ID가 청크 pages에, row_id가 policy_table.csv에 존재
    pages = {p for c in read_jsonl(kb_dir / "chunks.jsonl") for p in c["pages"]}
    table = load_table(kb_dir)
    bad = []
    for g in all_gold:
        for e in g["evidence_ids"]:
            if PAGE_ID_RE.match(e):
                ok = e in pages
            elif ROW_ID_RE.match(e):
                ok = e in table
            else:
                ok = False
            if not ok:
                bad.append(f"{g['question_id']}:{e}")
    n_ev = sum(len(g["evidence_ids"]) for g in all_gold)
    check(not bad, "evidence_ids의 쪽 ID와 row_id 존재", f"근거 {n_ev}개 중 없음 {len(bad)}개 {bad[:5]}")

    # 5) calc_spec으로 표에서 다시 계산한 값이 expected와 허용 오차 안에서 같음
    bad, n_calc = [], 0
    for g in all_gold:
        spec = g["calc_spec"]
        if g["qtype"] in calc_qtypes:
            n_calc += 1
            if not spec:
                bad.append(f"{g['question_id']}: calc_spec 없음")
                continue
            try:
                ref = reference_value(spec, table)
            except (KeyError, ValueError, ZeroDivisionError) as ex:
                bad.append(f"{g['question_id']}: 계산 실패 {ex}")
                continue
            if not value_matches(ref, g["expected"], g["tol"], zero_abs):
                bad.append(f"{g['question_id']}: 참조값 {ref} vs {g['expected']}")
            missing = [r for r in spec["row_ids"] if r not in g["evidence_ids"]]
            if missing:
                bad.append(f"{g['question_id']}: calc row {missing}가 evidence_ids에 없음")
        elif spec is not None:
            bad.append(f"{g['question_id']}: 계산 유형이 아닌데 calc_spec 있음")
    check(not bad, "calc_spec 재계산 값과 expected 일치", f"계산 문항 {n_calc}개 중 문제 {len(bad)}건 {bad[:3]}")

    # 6) no_evidence 규칙
    bad = []
    for g in all_gold:
        qid = g["question_id"]
        if g["qtype"] == "no_evidence":
            if g["abstain_expected"] is not True:
                bad.append(f"{qid}: abstain_expected가 true가 아님")
            if g["evidence_ids"]:
                bad.append(f"{qid}: evidence_ids가 비어 있지 않음")
            if g["expected"]:
                bad.append(f"{qid}: expected가 비어 있지 않음")
        else:
            if g["abstain_expected"] is not False:
                bad.append(f"{qid}: abstain_expected가 false가 아님")
            if not g["evidence_ids"]:
                bad.append(f"{qid}: evidence_ids가 비어 있음")
            if not g["expected"]:
                bad.append(f"{qid}: expected가 비어 있음")
    n_no = sum(g["qtype"] == "no_evidence" for g in all_gold)
    check(not bad, "no_evidence 규칙", f"no_evidence {n_no}개, 문제 {len(bad)}건 {bad[:3]}")

    # 7) 분할 사이 질문 문장 겹침 0 (공백 정리 후 비교)
    seen, overlap = {}, []
    for s in splits:
        for q in questions[s]:
            key = re.sub(r"\s+", " ", q["question"]).strip()
            if key in seen and seen[key] != s:
                overlap.append(f"{seen[key]}/{s}:{q['question_id']}")
            seen.setdefault(key, s)
    check(not overlap, "분할 사이 질문 문장 겹침 0", f"겹침 {len(overlap)}개 {overlap[:3]}")

    # 8) data/eval/manifest.json에 기록한 SHA-256 일치
    mpath = eval_dir / "manifest.json"
    files = [(eval_dir / f"{kind}_{s}.jsonl").as_posix() for s in splits for kind in ("questions", "gold")]
    if mpath.exists():
        recorded = json.loads(mpath.read_text(encoding="utf-8"))
        actual = {f: sha256_file(f) for f in files}
        mismatch = sorted(k for k in set(recorded) | set(actual) if recorded.get(k) != actual.get(k))
        check(not mismatch, "data/eval/manifest.json에 기록한 SHA-256 일치", f"파일 {len(actual)}개, 불일치 {mismatch}")
    else:
        check(False, "data/eval/manifest.json에 기록한 SHA-256 일치", "manifest.json 없음")

    return results


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--log", help="로그 파일 경로. 기본값은 설정 파일의 log")
    args = p.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    log = Path(args.log or cfg["log"])

    cmd = "python -m agent_eval.check_gold " + " ".join(argv if argv is not None else sys.argv[1:])
    lines = [f"$ {cmd}", f"eval_dir={cfg['eval_dir']} kb_dir={cfg['kb_dir']}"]
    results = check_gold(cfg)
    for ok, name, detail in results:
        lines.append(f"[{'Pass' if ok else 'Fail'}] {name} ({detail})")
    code = 0 if all(ok for ok, _, _ in results) else 1
    lines.append(f"exit={code}")

    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text, encoding="utf-8", newline="\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
