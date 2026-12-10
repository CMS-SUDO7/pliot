"""도구 명세: 입력 타입, 출력 타입, 오류 코드 (실행_평가_규격.md 2절).

도구는 search_docs, query_table, calculate 3개이다. TOOL_SPECS는 모델에 넘기는
함수 정의(JSON Schema)로도 쓴다. 도구는 오류가 나도 예외를 던지지 않고
{"result": None, "error": <오류 코드>} 형태로 돌려준다.
"""

# ---------------------------------------------------------------- 오류 코드
EMPTY_QUERY = "EMPTY_QUERY"          # search_docs: query가 빈 문자열
UNKNOWN_COLUMN = "UNKNOWN_COLUMN"    # query_table: 표에 없는 열
NO_ROWS = "NO_ROWS"                  # query_table: 조건에 맞는 행이 없음
UNKNOWN_OP = "UNKNOWN_OP"            # calculate: 알 수 없는 op
DIVIDE_BY_ZERO = "DIVIDE_BY_ZERO"    # calculate: 0으로 나누기
BAD_VALUES = "BAD_VALUES"            # calculate: 숫자가 아닌 값, 값 개수가 op에 맞지 않음
UNKNOWN_TOOL = "UNKNOWN_TOOL"        # 에이전트: 명세에 없는 도구 요청

CALC_OPS = ("sum", "mean", "diff", "ratio", "pct_change")

# ---------------------------------------------------------------- 입력·출력 명세
# input: 모델에 보이는 JSON Schema / output: 반환 형식 설명 / errors: 가능한 오류 코드
TOOL_CONTRACTS = {
    "search_docs": {
        "description": "정책 문서 청크를 검색한다. 문서에 적힌 조건, 한도, 금리, 일정, 대상 같은 사실을 찾을 때 쓴다.",
        "input": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "찾을 내용(한국어 검색어)"},
                "k": {"type": "integer", "description": "가져올 청크 수. 생략하면 설정값"},
            },
            "required": ["query"],
        },
        "output": "list[{chunk_id: str, score: float, text: str}] (점수 내림차순 상위 k개)",
        "errors": [EMPTY_QUERY],
    },
    "query_table": {
        "description": "학자금대출 잔액 표(policy_table.csv)에서 조건에 맞는 행을 조회한다. "
                       "filters는 {열 이름: 값} 또는 {열 이름: [값, ...]}이고 모든 조건을 만족하는 행만 돌려준다.",
        "input": {
            "type": "object",
            "properties": {
                "filters": {"type": "object", "description": "조건. 값은 표에 저장된 형식 그대로 적는다. "
                                                             "예 {\"product\": \"일반상환학자금_등록금\", \"loan_year\": 2015, \"loan_term\": 1}"},
                "columns": {"type": "array", "items": {"type": "string"}, "description": "돌려받을 열 이름 목록"},
            },
            "required": ["filters", "columns"],
        },
        "output": "list[{row_id: str, <요청한 열>: 값}]",
        "errors": [UNKNOWN_COLUMN, NO_ROWS],
    },
    "calculate": {
        "description": "숫자 계산을 한다. op는 sum, mean, diff(첫째-둘째), ratio(첫째/둘째), "
                       "pct_change((둘째-첫째)/첫째*100) 가운데 하나이다. values 순서가 결과를 바꾼다.",
        "input": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": list(CALC_OPS)},
                "values": {"type": "array", "items": {"type": "number"}, "description": "계산할 숫자 목록"},
            },
            "required": ["op", "values"],
        },
        "output": "{value: float, op: str, inputs: list[float]}",
        "errors": [UNKNOWN_OP, DIVIDE_BY_ZERO, BAD_VALUES],
    },
}

TOOL_NAMES = tuple(TOOL_CONTRACTS)


def tool_specs_for_model(table_columns=None, column_docs=None):
    """Ollama /api/chat 의 tools 인자 형식.

    column_docs(열마다 타입, 단위, 뜻, 값 형식)가 있으면 query_table 설명에 넣고,
    없으면 열 이름만 넣는다(agent-v1 동작).
    """
    specs = []
    for name, c in TOOL_CONTRACTS.items():
        desc = c["description"]
        if name == "query_table" and column_docs:
            desc += "\n열 설명:\n" + column_docs
        elif name == "query_table" and table_columns:
            desc += " 사용할 수 있는 열: " + ", ".join(table_columns)
        specs.append({"type": "function", "function": {"name": name, "description": desc, "parameters": c["input"]}})
    return specs
