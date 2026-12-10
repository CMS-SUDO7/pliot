"""모델 호출 모듈. 모든 모델 호출은 이 모듈의 LLMClient.chat 하나를 거친다.

- 요청(모델 이름, 메시지, 도구 명세, 생성 설정, 응답 형식)을 정렬한 JSON으로 만들고
  그 SHA-256(prompt_sha256)을 이름으로 응답을 outputs/llm_cache/<prompt_sha256>.json에 저장한다.
- 같은 요청이 다시 오면 네트워크 없이 캐시를 돌려준다(cache_hit=True).
- replay 모드는 캐시만 읽는다. 캐시에 없으면 CacheMiss를 던진다.
"""
import hashlib
import json
import time
from pathlib import Path

import requests


class CacheMiss(Exception):
    def __init__(self, prompt_sha256):
        super().__init__(prompt_sha256)
        self.prompt_sha256 = prompt_sha256


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def request_sha256(body):
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


class LLMClient:
    def __init__(self, cfg, cache_dir, replay=False):
        m = cfg["model"]
        self.host = m["host"].rstrip("/")
        self.model = m["name"]
        self.options = dict(m.get("options", {}))
        self.timeout = m.get("timeout_s", 600)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.replay = replay
        self._version = None

    # 모델 버전: Ollama에 기록된 모델 digest 앞 12자리. replay에서는 캐시 항목의 값을 쓴다
    def model_version(self):
        if self._version is None:
            try:
                tags = requests.get(f"{self.host}/api/tags", timeout=10).json()["models"]
                digest = next(t["digest"] for t in tags if t["name"] == self.model)
                self._version = digest[:12]
            except Exception:
                self._version = "unknown"
        return self._version

    def build_request(self, messages, tools=None, fmt=None):
        body = {"model": self.model, "messages": messages, "stream": False, "options": self.options}
        if tools:
            body["tools"] = tools
        if fmt:
            body["format"] = fmt
        return body

    def chat(self, messages, tools=None, fmt=None):
        """모델을 한 번 호출한다.

        돌려주는 값: {prompt_sha256, model, model_version, params, cache_hit, message, duration_ms}
        message는 Ollama 응답의 message(role, content, tool_calls)이다.
        """
        body = self.build_request(messages, tools, fmt)
        sha = request_sha256(body)
        path = self.cache_dir / f"{sha}.json"
        t0 = time.perf_counter()
        if path.exists():
            entry = json.loads(path.read_text(encoding="utf-8"))
            cache_hit = True
        elif self.replay:
            raise CacheMiss(sha)
        else:
            r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
            r.raise_for_status()
            resp = r.json()
            entry = {"prompt_sha256": sha,
                     "model": self.model,
                     "model_version": self.model_version(),
                     "request": body,
                     "response": {"message": resp.get("message", {}),
                                  "done_reason": resp.get("done_reason"),
                                  "eval_count": resp.get("eval_count"),
                                  "prompt_eval_count": resp.get("prompt_eval_count")}}
            path.write_text(json.dumps(entry, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
            cache_hit = False
        return {"prompt_sha256": sha,
                "model": entry["model"],
                "model_version": entry["model_version"],
                "params": {"options": self.options, "format": fmt, "tools": [t["function"]["name"] for t in tools or []]},
                "cache_hit": cache_hit,
                "message": entry["response"]["message"],
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1)}
