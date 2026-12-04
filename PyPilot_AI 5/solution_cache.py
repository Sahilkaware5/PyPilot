"""Cache of VERIFIED solutions (every test passed), keyed by the problem text.

Only solutions that passed their tests are stored, so a cache hit is instant and
never serves a known-bad answer. Delete the folder (or use the button on the
Environment page) to clear it.
"""
import hashlib
import json
import os
from pathlib import Path


def _dir() -> Path:
    path = Path(os.getenv("PYPILOT_CACHE_DIR", Path(__file__).with_name(".pypilot_cache")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _file(problem: str) -> Path:
    key = hashlib.sha256(" ".join(problem.split()).lower().encode("utf-8")).hexdigest()[:32]
    return _dir() / f"{key}.json"


def get(problem: str) -> dict | None:
    try:
        return json.loads(_file(problem).read_text(encoding="utf-8"))
    except Exception:
        return None


def put(problem: str, solution: dict) -> None:
    try:
        _file(problem).write_text(json.dumps(solution, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass  # caching is best-effort


def count() -> int:
    return len(list(_dir().glob("*.json")))


def clear() -> int:
    files = list(_dir().glob("*.json"))
    for f in files:
        f.unlink(missing_ok=True)
    return len(files)
