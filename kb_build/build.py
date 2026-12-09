"""지식 베이스 파일과 검색 인덱스를 만든다.

python -m kb_build.build --config configs/kb.yaml --output data/kb
python -m kb_build.build --config configs/kb.yaml --invalid --output data/kb/invalid_cases

만드는 파일 (자료_평가셋_규격.md 2절)
- chunks.jsonl      chunk_id, doc_id, text, pages, source_url, license, retrieved_at
- documents.csv     doc_id, title, publisher, source_url, license, retrieved_at
- policy_table.csv  row_id + 설정 파일 table_columns 열 + derived_columns 열
- table_schema.json 열 이름, 타입, 단위, 설명
- manifest.json     규칙 버전, Python과 라이브러리 버전, 수량, 파일별 SHA-256
- index/            TF-IDF 검색 인덱스 (manifest 해시 대상에서 제외)
"""
import argparse
import csv
import hashlib
import html
import io
import json
import platform
import re
import shutil
import sys
import zipfile
from pathlib import Path

import yaml

RAW_ENCODINGS = ("utf-8-sig", "cp949")
HASH_EXCLUDE_DIRS = ("index", "invalid_cases")


# ---------------------------------------------------------------- 문서 본문 추출
def extract_html(path):
    """정책브리핑 정책뉴스: view_cont 본문만. 사진·이미지는 저작권이 없어 뺀다."""
    s = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r'<div class="view_cont">(.*?)<div class="article_footer">', s, re.S)
    body = m.group(1) if m else ""
    body = re.sub(r'<div class="imageWrap">.*?</figure>\s*</div>', " ", body, flags=re.S)
    body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", body, flags=re.S)
    body = re.sub(r"<br\s*/?>|</p>|</li>|</h\d>", "\n", body)
    body = re.sub(r"<[^>]+>", " ", body)
    return [html.unescape(body)]  # 쪽 번호가 없는 문서는 한 쪽


def extract_pdf(path):
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return [p.extract_text() or "" for p in reader.pages]


def extract_hwpx(path):
    """HWPX(zip 안의 XML): 문단(hp:p)마다 글자(hp:t)를 이어 붙인다. 쪽 정보가 없어 한 쪽."""
    z = zipfile.ZipFile(path)
    names = sorted(n for n in z.namelist() if re.fullmatch(r"Contents/section\d+\.xml", n))
    lines = []
    for n in names:
        xml = z.read(n).decode("utf-8")
        for para in re.findall(r"<hp:p\b.*?</hp:p>", xml, re.S):
            t = "".join(re.findall(r"<hp:t[^>]*>([^<]*)</hp:t>", para))
            lines.append(html.unescape(t))
    return ["\n".join(lines)]


EXTRACTORS = {"html": extract_html, "pdf": extract_pdf, "hwpx": extract_hwpx}


def clean_lines(text, drop_patterns, min_chars, drop_blocks=()):
    out = []
    in_block = None
    for line in text.splitlines():
        line = re.sub(r"[ \t 　]+", " ", line).strip()
        if in_block is None:
            in_block = next((b for b in drop_blocks if re.search(b["start"], line)), None)
        if in_block is not None:
            if re.search(in_block["end"], line):
                in_block = None
            else:
                continue
        if len(line) < min_chars:
            continue
        if re.fullmatch(r"-\s*\d+\s*-", line):  # PDF 쪽 번호 "- 1 -"
            continue
        if any(re.search(p, line) for p in drop_patterns):
            continue
        out.append(line)
    return out


# ---------------------------------------------------------------- 청크 분할
def page_id(doc_id, n):
    return f"{doc_id}#p{n:03d}"


def chunk_document(doc_id, pages_lines, max_chars, overlap_chars):
    """줄 단위로 max_chars까지 채워 청크를 만든다. 다음 청크는 앞 청크 끝의
    overlap_chars 글자 분량의 줄을 다시 담는다. 청크의 pages는 담긴 줄의 쪽 ID."""
    units = []  # (page_no, text) — 긴 줄은 max_chars 단위로 자른다
    for pno, lines in enumerate(pages_lines, start=1):
        for line in lines:
            for i in range(0, len(line), max_chars):
                units.append((pno, line[i:i + max_chars]))

    chunks, cur = [], []
    for unit in units:
        size = sum(len(t) + 1 for _, t in cur)
        if cur and size + len(unit[1]) > max_chars:
            chunks.append(cur)
            keep, kept = [], 0
            for u in reversed(cur):
                if kept + len(u[1]) > overlap_chars:
                    break
                keep.insert(0, u)
                kept += len(u[1]) + 1
            cur = keep
        cur.append(unit)
    if cur:
        chunks.append(cur)

    out = []
    for i, c in enumerate(chunks, start=1):
        pages = sorted({p for p, _ in c})
        out.append({
            "chunk_id": f"{doc_id}#c{i:03d}",
            "body": "\n".join(t for _, t in c),
            "pages": [page_id(doc_id, p) for p in pages],
        })
    return out


# ---------------------------------------------------------------- 표
def read_raw_csv(path):
    data = path.read_bytes()
    for enc in RAW_ENCODINGS:
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return list(csv.DictReader(io.StringIO(text)))


def to_number(value, typ):
    v = str(value).strip().replace(",", "")
    return int(v) if typ == "integer" else float(v)


def build_table(cfg, raw_dir):
    t = cfg["table"]
    rows = read_raw_csv(raw_dir / f'{t["table_id"]}.{t["format"]}')
    cols = cfg["table_columns"]
    derived = cfg.get("derived_columns", [])
    table = []
    for i, r in enumerate(rows, start=1):
        out = {"row_id": f"R{i:04d}"}
        for c in cols:
            v = r[c["source"]].strip()
            out[c["name"]] = to_number(v, c["type"]) if c["type"] in ("integer", "number") else v
        for d in derived:
            out[d["name"]] = round(out[d["from"]] / d["divide_by"], d["round"])
        table.append(out)
    schema = [{"name": "row_id", "type": "string", "unit": "", "description": "행 ID(R+네 자리)"}]
    schema += [{k: c[k] for k in ("name", "type", "unit", "description")} | {"source_column": c["source"]} for c in cols]
    schema += [{k: d[k] for k in ("name", "type", "unit", "description")} | {"derived_from": d["from"]} for d in derived]
    return table, schema


# ---------------------------------------------------------------- 쓰기
def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path, records, fields):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in fields})


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashed_files(out_dir):
    """manifest 해시 대상: index/, invalid_cases/, manifest.json을 뺀 파일을 경로순으로."""
    out_dir = Path(out_dir)
    files = []
    for p in sorted(out_dir.rglob("*")):
        rel = p.relative_to(out_dir).as_posix()
        if not p.is_file() or rel == "manifest.json" or rel.split("/")[0] in HASH_EXCLUDE_DIRS:
            continue
        files.append(rel)
    return files


def lib_versions():
    import numpy, pandas, pypdf, sklearn  # noqa: E401
    return {"numpy": numpy.__version__, "pandas": pandas.__version__, "pypdf": pypdf.__version__,
            "PyYAML": yaml.__version__, "scikit-learn": sklearn.__version__}


def make_manifest(cfg, out_dir, counts):
    return {
        "rule_version": cfg["rule_version"],
        "python": platform.python_version(),
        "libraries": lib_versions(),
        "chunking": cfg["chunking"],
        "index": cfg["index"],
        "counts": counts,
        "files": {rel: sha256_file(Path(out_dir) / rel) for rel in hashed_files(out_dir)},
    }


def build_index(cfg, chunks, out_dir):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    ix = cfg["index"]
    vec = TfidfVectorizer(analyzer=ix["analyzer"], ngram_range=(ix["ngram_min"], ix["ngram_max"]),
                          sublinear_tf=ix["sublinear_tf"])
    matrix = vec.fit_transform([c["text"] for c in chunks])
    idx_dir = Path(out_dir) / "index"
    idx_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vec, "matrix": matrix, "chunk_ids": [c["chunk_id"] for c in chunks]},
                idx_dir / "tfidf.joblib")


# ---------------------------------------------------------------- 구성
def build_kb(cfg):
    raw = Path(cfg["raw_dir"])
    fetch_log = json.loads((raw / "fetch_log.json").read_text(encoding="utf-8"))
    ch = cfg["chunking"]
    drop = cfg.get("redact", {}).get("drop_line_patterns", [])
    blocks = cfg.get("redact", {}).get("drop_blocks", [])

    documents, chunks = [], []
    for d in cfg["documents"]:
        pages = EXTRACTORS[d["format"]](raw / f'{d["doc_id"]}.{d["format"]}')
        pages_lines = [clean_lines(p, drop, ch["min_line_chars"], blocks) for p in pages]
        retrieved_at = fetch_log[d["doc_id"]]["retrieved_at"]
        documents.append({"doc_id": d["doc_id"], "title": d["title"], "publisher": d["publisher"],
                          "source_url": d["source_url"], "license": d["license"], "retrieved_at": retrieved_at})
        prefix = f'[{d["title"]} | {d["published_at"]}]\n' if ch.get("title_prefix") else ""
        for c in chunk_document(d["doc_id"], pages_lines, ch["max_chars"], ch["overlap_chars"]):
            chunks.append({"chunk_id": c["chunk_id"], "doc_id": d["doc_id"], "text": prefix + c["body"],
                           "pages": c["pages"], "source_url": d["source_url"], "license": d["license"],
                           "retrieved_at": retrieved_at})
    table, schema = build_table(cfg, raw)
    return documents, chunks, table, schema


def write_kb(cfg, out_dir, documents, chunks, table, schema, with_index=True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "chunks.jsonl", chunks)
    write_csv(out / "documents.csv", documents,
              ["doc_id", "title", "publisher", "source_url", "license", "retrieved_at"])
    write_csv(out / "policy_table.csv", table, [s["name"] for s in schema])
    write_json(out / "table_schema.json", {"table_id": cfg["table"]["table_id"], "title": cfg["table"]["title"],
                                           "columns": schema})
    if with_index:
        build_index(cfg, chunks, out)
    counts = {"documents": len(documents), "chunks": len(chunks), "table_rows": len(table)}
    manifest = make_manifest(cfg, out, counts)
    write_json(out / "manifest.json", manifest)
    return manifest


def make_invalid(cfg, out_dir, documents, chunks, table, schema):
    """오류 데이터: 출처 필드 누락, 중복 chunk_id, 숫자 열의 비숫자 값, manifest 해시 불일치를 1건씩."""
    bad_chunks = [dict(c) for c in chunks]
    bad_chunks[0]["source_url"] = ""                              # 1) 출처 필드 누락
    bad_chunks[2]["chunk_id"] = bad_chunks[1]["chunk_id"]         # 2) 중복 chunk_id
    bad_table = [dict(r) for r in table]
    bad_table[0]["loan_amount_won"] = "N/A"                      # 3) 숫자 열의 비숫자 값
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    # 설명 파일을 먼저 써서 manifest 해시에 포함시킨다 (불일치는 documents.csv 한 건만 남게)
    write_json(out / "README.json", {
        "purpose": "kb_build.validate 오류 검출 확인용 데이터",
        "errors": {
            "missing_source_field": f'{chunks[0]["chunk_id"]} source_url 빈 값',
            "duplicate_chunk_id": f'{chunks[2]["chunk_id"]} -> {chunks[1]["chunk_id"]}',
            "non_numeric_value": f'{table[0]["row_id"]} loan_amount_won = N/A',
            "manifest_hash_mismatch": "documents.csv 해시를 0으로 바꿈",
        },
    })
    manifest = write_kb(cfg, out, documents, bad_chunks, bad_table, schema, with_index=False)
    manifest["files"]["documents.csv"] = "0" * 64                # 4) manifest 해시 불일치
    write_json(out / "manifest.json", manifest)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--invalid", action="store_true", help="오류 데이터를 만든다")
    args = p.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    documents, chunks, table, schema = build_kb(cfg)
    if args.invalid:
        make_invalid(cfg, args.output, documents, chunks, table, schema)
        print(f"invalid cases -> {args.output}")
        return 0
    m = write_kb(cfg, args.output, documents, chunks, table, schema)
    c = m["counts"]
    print(f'documents={c["documents"]} chunks={c["chunks"]} table_rows={c["table_rows"]} -> {args.output}')
    return 0


if __name__ == "__main__":
    sys.exit(main())
