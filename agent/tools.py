"""도구 구현: search_docs, query_table, calculate.

- 지식 베이스(data/kb)만 읽는다. 정답 파일(data/eval/gold_*.jsonl)은 읽지 않는다.
- 오류가 나도 예외를 던지지 않고 {"result": None, "error": 코드}를 돌려준다.
- 정상 결과는 {"result": ..., "error": None}.
"""
import csv
import json
import math
from pathlib import Path

from agent import tool_contracts as tc


def _ok(result):
    return {"result": result, "error": None}


def _err(code, message=""):
    return {"result": None, "error": code, "message": message}


class Tools:
    def __init__(self, kb_dir, default_k):
        import joblib
        kb = Path(kb_dir)
        self.default_k = int(default_k)
        self.chunks = {}
        with open(kb / "chunks.jsonl", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                self.chunks[c["chunk_id"]] = c
        ix = joblib.load(kb / "index" / "tfidf.joblib")
        self.vectorizer, self.matrix, self.chunk_ids = ix["vectorizer"], ix["matrix"], ix["chunk_ids"]
        schema = json.loads((kb / "table_schema.json").read_text(encoding="utf-8"))["columns"]
        self.col_types = {c["name"]: c["type"] for c in schema}
        with open(kb / "policy_table.csv", encoding="utf-8") as f:
            self.rows = [self._typed(r) for r in csv.DictReader(f)]

    def _typed(self, row):
        out = {}
        for k, v in row.items():
            t = self.col_types.get(k)
            if t == "integer":
                out[k] = int(v)
            elif t == "number":
                out[k] = float(v)
            else:
                out[k] = v
        return out

    @property
    def table_columns(self):
        return list(self.col_types)

    # ------------------------------------------------------------ search_docs
    def search_docs(self, query, k=None):
        if not isinstance(query, str) or not query.strip():
            return _err(tc.EMPTY_QUERY, "query가 빈 문자열")
        k = self.default_k if k in (None, "") else int(k)
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.chunk_ids[i]))[:k]
        return _ok([{"chunk_id": self.chunk_ids[i], "score": round(float(scores[i]), 4),
                     "text": self.chunks[self.chunk_ids[i]]["text"]} for i in order])

    # ------------------------------------------------------------ query_table
    def _match(self, row, col, cond):
        v = row[col]
        conds = cond if isinstance(cond, list) else [cond]
        for c in conds:
            if isinstance(v, (int, float)) and not isinstance(c, bool):
                try:
                    if float(c) == float(v):
                        return True
                except (TypeError, ValueError):
                    pass
            elif str(c).strip() == str(v).strip():
                return True
        return False

    def query_table(self, filters, columns):
        if not isinstance(filters, dict) or not isinstance(columns, list):
            return _err(tc.UNKNOWN_COLUMN, "filters는 객체, columns는 목록이어야 함")
        unknown = [c for c in list(filters) + list(columns) if c not in self.col_types]
        if unknown:
            return _err(tc.UNKNOWN_COLUMN, f"없는 열: {unknown}")
        hits = [r for r in self.rows if all(self._match(r, c, cond) for c, cond in filters.items())]
        if not hits:
            return _err(tc.NO_ROWS, f"조건에 맞는 행 없음: {filters}")
        cols = [c for c in columns if c != "row_id"]
        return _ok([{"row_id": r["row_id"], **{c: r[c] for c in cols}} for r in hits])

    # ------------------------------------------------------------ calculate
    def calculate(self, op, values):
        if op not in tc.CALC_OPS:
            return _err(tc.UNKNOWN_OP, f"op는 {tc.CALC_OPS} 가운데 하나")
        if not isinstance(values, list) or not values:
            return _err(tc.BAD_VALUES, "values는 숫자 목록이어야 함")
        try:
            nums = [float(str(v).replace(",", "")) for v in values]
        except (TypeError, ValueError):
            return _err(tc.BAD_VALUES, f"숫자가 아닌 값: {values}")
        if any(math.isnan(x) or math.isinf(x) for x in nums):
            return _err(tc.BAD_VALUES, "NaN 또는 무한대")
        if op in ("diff", "ratio", "pct_change") and len(nums) != 2:
            return _err(tc.BAD_VALUES, f"{op}는 값 2개가 필요함")
        if op == "sum":
            value = sum(nums)
        elif op == "mean":
            value = sum(nums) / len(nums)
        elif op == "diff":
            value = nums[0] - nums[1]
        elif op == "ratio":
            if nums[1] == 0:
                return _err(tc.DIVIDE_BY_ZERO, "둘째 값이 0")
            value = nums[0] / nums[1]
        else:  # pct_change
            if nums[0] == 0:
                return _err(tc.DIVIDE_BY_ZERO, "첫째 값이 0")
            value = (nums[1] - nums[0]) / nums[0] * 100
        return _ok({"value": value, "op": op, "inputs": nums})

    # ------------------------------------------------------------ 호출 진입점
    def call(self, name, args):
        """에이전트가 쓰는 진입점. 명세에 없는 도구, 잘못된 인자도 오류 결과로 돌려준다."""
        if name not in tc.TOOL_NAMES:
            return _err(tc.UNKNOWN_TOOL, f"명세에 없는 도구: {name}")
        # 인자 형식이 틀리면 그 도구의 명세에 있는 오류 코드로 돌려준다
        fallback = {"search_docs": tc.EMPTY_QUERY, "query_table": tc.UNKNOWN_COLUMN,
                    "calculate": tc.BAD_VALUES}[name]
        if not isinstance(args, dict):
            return _err(fallback, "인자는 객체여야 함")
        try:
            if name == "search_docs":
                return self.search_docs(args.get("query", ""), args.get("k"))
            if name == "query_table":
                return self.query_table(args.get("filters", {}), args.get("columns", []))
            return self.calculate(args.get("op"), args.get("values"))
        except Exception as e:  # 도구 오류로 프로그램이 끝나지 않게
            return _err(fallback, f"{type(e).__name__}: {e}")
