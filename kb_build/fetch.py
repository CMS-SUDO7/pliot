"""설정 파일에 적은 주소의 파일만 data/raw/ 에 내려받는다.

python -m kb_build.fetch --config configs/kb.yaml

내려받은 파일마다 저장 경로, 크기, SHA-256, 내려받은 시각을
data/raw/fetch_log.json 에 남긴다. kb_build.build 는 이 기록의
retrieved_at 을 청크의 출처 필드로 쓴다.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def targets(cfg):
    """(id, url, 저장 파일명) 목록. 문서와 표를 같은 방식으로 다룬다."""
    for d in cfg["documents"]:
        yield d["doc_id"], d["download_url"], f'{d["doc_id"]}.{d["format"]}'
    t = cfg["table"]
    yield t["table_id"], t["download_url"], f'{t["table_id"]}.{t["format"]}'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    raw = Path(cfg["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    http = cfg.get("http", {})
    headers = {"User-Agent": http.get("user_agent", "Mozilla/5.0")}
    timeout = http.get("timeout_sec", 60)

    log_path = raw / "fetch_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}

    failed = 0
    for item_id, url, name in targets(cfg):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"[Fail] {item_id} {url} {e}")
            failed += 1
            continue
        out = raw / name
        out.write_bytes(r.content)
        log[item_id] = {
            "file": name,
            "url": url,
            "bytes": len(r.content),
            "sha256": hashlib.sha256(r.content).hexdigest(),
            "retrieved_at": datetime.now(timezone.utc).date().isoformat(),
        }
        print(f"[Pass] {item_id} -> {out} ({len(r.content):,} bytes)")

    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"exit={1 if failed else 0}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
