import json
import os
import re
import urllib.error
import urllib.request

import solution_cache

_SYSTEM_TEMPLATE = """
You are PyPilot AI, a careful Python programming assistant.
Return only one valid JSON object with exactly these keys:
"title", "explanation", "code", "tests".
- title: short solution title.
- explanation: {explain}
- code: complete runnable Python 3 program. Read input from stdin when appropriate.
- tests: list of {tests} objects, each with "input" and "expected_output" strings.
Use plain Python standard library unless the problem explicitly requires otherwise.
IMPORTANT: inside the JSON "code" string, write every backslash of the Python source as two
backslashes, e.g. print("a\\\\nb"), so that newlines inside Python strings survive.
Test cases must be realistic and expected_output must exactly match stdout, excluding
leading/trailing whitespace. Do not include markdown fences around code.
"""

SYSTEM_PROMPT = _SYSTEM_TEMPLATE.format(explain="concise explanation for a beginner.", tests="1 to 5")

JSON_ESCAPE_NOTE = (
    'IMPORTANT: inside the JSON "code" string, write every backslash of the Python source as two '
    'backslashes, e.g. print("a\\\\nb"), so that newlines inside Python strings survive.\n'
)


class TruncatedResponse(RuntimeError):
    """The model hit its output limit mid-answer; `.partial` holds what it wrote."""

    def __init__(self, partial: str, limit: int):
        super().__init__(f"The AI answer was cut off at {limit} tokens.")
        self.partial = partial
        self.limit = limit


DEFAULT_MODEL = "qwen2.5-coder:3b"
DEFAULT_URL = "http://localhost:11434/api/generate"

# Process-wide speed setting, toggled from the sidebar.
_settings = {"fast": False}


def set_fast_mode(enabled: bool) -> None:
    _settings["fast"] = bool(enabled)


def fast_mode() -> bool:
    return _settings["fast"]


def system_prompt() -> str:
    if fast_mode():
        return _SYSTEM_TEMPLATE.format(explain="ONE short sentence.", tests="2 to 3")
    return SYSTEM_PROMPT


def get_model(role: str = "solve") -> str:
    """Model for a role: 'solve' (default), 'detect' (fast model for reading PDFs), 'repair' (strong model)."""
    main = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    if role == "repair":
        return os.getenv("OLLAMA_REPAIR_MODEL", "").strip() or main
    if role == "detect":
        return os.getenv("OLLAMA_DETECT_MODEL", "").strip() or main
    return main


def set_model(name: str, role: str = "solve") -> None:
    """Switch a model for this process (used by the sidebar pickers). Empty name = same as solve model."""
    var = {"solve": "OLLAMA_MODEL", "repair": "OLLAMA_REPAIR_MODEL", "detect": "OLLAMA_DETECT_MODEL"}[role]
    os.environ[var] = name.strip()


def _base_url() -> str:
    url = os.getenv("OLLAMA_URL", DEFAULT_URL).strip()
    return url.split("/api/")[0].rstrip("/")


def list_models() -> list[str]:
    """Return the models installed in the local Ollama (empty list if unreachable)."""
    try:
        with urllib.request.urlopen(f"{_base_url()}/api/tags", timeout=3) as response:
            data = json.loads(response.read().decode("utf-8"))
        return sorted(m["name"] for m in data.get("models", []))
    except Exception:
        return []


def ollama_online() -> bool:
    try:
        with urllib.request.urlopen(f"{_base_url()}/api/tags", timeout=2):
            return True
    except Exception:
        return False


def _call_ollama(prompt: str, system: str | None = None, model: str | None = None, on_token=None,
                 num_predict: int | None = None, temperature: float | None = None,
                 repeat_penalty: float | None = None) -> str:
    """Stream a completion from Ollama. `on_token(chars_so_far)` is called as text arrives."""
    model = model or get_model()
    system = system if system is not None else system_prompt()
    url = os.getenv("OLLAMA_URL", DEFAULT_URL).strip()
    default_predict = "1536" if fast_mode() else "3072"
    num_predict = num_predict or int(os.getenv("OLLAMA_NUM_PREDICT", default_predict))

    payload = {
        "model": model,
        "system": system,
        "prompt": prompt,
        "stream": True,
        "format": "json",
        "keep_alive": "30m",
        "options": {
            "temperature": 0.1 if temperature is None else temperature,
            "repeat_penalty": 1.1 if repeat_penalty is None else repeat_penalty,
            "num_predict": num_predict,
            "num_ctx": 4096,
        },
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    parts: list[str] = []
    final: dict = {}
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            for line in response:
                if not line.strip():
                    continue
                chunk = json.loads(line.decode("utf-8"))
                if chunk.get("error"):
                    raise RuntimeError(f"Ollama error: {chunk['error']}")
                parts.append(chunk.get("response", ""))
                if on_token:
                    on_token(sum(len(p) for p in parts))
                if chunk.get("done"):
                    final = chunk
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError(f"Model '{model}' is not installed. Run: ollama pull {model}") from exc
        raise RuntimeError(f"Ollama returned HTTP {exc.code}.") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Make sure Ollama is running "
            "and the local API is available at http://localhost:11434."
        ) from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama took too long to respond. Try again or use a smaller model.") from exc

    raw = "".join(parts).strip()
    if not raw:
        raise RuntimeError("Ollama returned an empty response.")
    if final.get("done_reason") == "length":
        raise TruncatedResponse(raw, num_predict)

    eval_seconds = final.get("eval_duration", 0) / 1e9
    eval_count = final.get("eval_count", 0)
    tps = eval_count / eval_seconds if eval_seconds else 0
    print(f"[Ollama:{model}] Total: {final.get('total_duration', 0) / 1e9:.1f}s | Tokens: {eval_count} | {tps:.1f} tok/s")
    return raw


def _close_truncated(text: str) -> str:
    """Best-effort repair of JSON cut off mid-way: close the open string, then open brackets."""
    stack, in_string, escape = [], False, False
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    if in_string:
        if escape:
            text = text[:-1]
        text += '"'
    text = text.rstrip().rstrip(",:")
    return text + "".join(reversed(stack))


def parse_json_response(raw: str) -> dict:
    """Parse model output into a dict, tolerating fences, stray prose, raw newlines and truncation."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start == -1:
        raise RuntimeError("The AI response was not valid JSON.")
    candidates = [text, text[start:]]
    end = text.rfind("}")
    if end > start:
        candidates.append(text[start : end + 1])
    candidates.append(_close_truncated(text[start:]))
    last_exc = None
    for candidate in candidates:
        try:
            value = json.loads(candidate, strict=False)  # strict=False allows raw newlines inside strings
        except json.JSONDecodeError as exc:
            last_exc = exc
            continue
        if isinstance(value, dict):
            return value
    raise RuntimeError(f"The AI response was not valid JSON: {last_exc}")


def strip_code_fences(code: str) -> str:
    code = code.strip()
    if code.startswith("```"):
        code = re.sub(r"^```[a-zA-Z]*\n?", "", code)
        code = re.sub(r"\n?```$", "", code)
    return code


class MissingTests(RuntimeError):
    """The code is fine but the model gave no usable tests; `.result` holds the rest."""

    def __init__(self, result: dict):
        super().__init__("The AI returned no usable test cases.")
        self.result = result


def repair_string_newlines(code: str) -> str:
    """Fix the classic small-model bug where `\\n` inside a Python string became a real line break.

    e.g. print(f"Total:<newline>{x}")  ->  print(f"Total:\\n{x}")
    """
    for _ in range(80):
        try:
            compile(code, "<generated>", "exec")
            return code
        except SyntaxError as exc:
            if "unterminated" not in (exc.msg or "") or not exc.lineno:
                return code
            lines = code.split("\n")
            i = exc.lineno - 1
            if i + 1 >= len(lines):
                return code
            lines[i] = lines[i] + "\\n" + lines.pop(i + 1)
            code = "\n".join(lines)
    return code


def _coerce_test(test):
    if not isinstance(test, dict):
        return None
    out = {}
    for key in ("input", "expected_output"):
        value = test.get(key, "")
        if value is None:
            value = ""
        elif isinstance(value, (int, float, bool)):
            value = str(value)
        elif isinstance(value, list):
            value = "\n".join(str(v) for v in value)
        if not isinstance(value, str):
            return None
        out[key] = value
    return out


def clean_tests(tests, max_tests: int = 10) -> list[dict]:
    """Keep the usable tests: coerce simple types, drop malformed ones, trim to max_tests."""
    if not isinstance(tests, list):
        return []
    cleaned = [t for t in (_coerce_test(t) for t in tests) if t is not None]
    return cleaned[:max_tests]


def validate_solution(result: dict, max_tests: int = 10) -> dict:
    for key in ("title", "explanation", "code"):
        if key not in result:
            raise RuntimeError(f"The AI response is missing the '{key}' field.")
    if not isinstance(result["code"], str) or not result["code"].strip():
        raise RuntimeError("The AI returned invalid Python code.")
    code = repair_string_newlines(strip_code_fences(result["code"]))
    try:
        compile(code, "<generated>", "exec")
    except SyntaxError as exc:
        raise RuntimeError(f"The generated code has a syntax error (line {exc.lineno}): {exc.msg}") from exc
    result["code"] = code
    if not isinstance(result["title"], str):
        result["title"] = "Python solution"
    if not isinstance(result["explanation"], str):
        result["explanation"] = ""
    tests = clean_tests(result.get("tests"), max_tests)
    result["tests"] = tests
    if not tests:
        raise MissingTests(result)
    return result


def _fill_tests(prompt: str, result: dict, max_tests: int, model: str | None) -> dict:
    """The code is valid but has no tests: ask for tests only (a short, cheap call)."""
    ask = (
        f"Task:\n{prompt[:3000]}\n\nPython program:\n{result['code']}\n\n"
        'Write 2 to 3 test cases for this program. Return ONLY JSON: {"tests": [{"input": "...", '
        '"expected_output": "..."}]}. expected_output must be exactly what the program prints for that input.'
    )
    raw = _call_ollama(ask, "Return only a JSON object.", model=model, num_predict=700)
    tests = clean_tests(parse_json_response(raw).get("tests"), max_tests)
    if not tests:
        raise RuntimeError("The AI returned no usable test cases.")
    result["tests"] = tests
    return result


def generate_validated(prompt: str, system: str | None = None, max_tests: int = 10, retries: int = 2,
                       model: str | None = None, on_token=None) -> dict:
    """Call the model and validate the answer, escalating on trouble.

    - Output cut off (usually the model looping): salvage if possible; otherwise retry with the
      same budget (a bigger one just loops longer), a higher temperature, a repeat penalty and a
      request to be brief.
    - Retries use the strong "repair" model when one is configured.
    - Invalid answer: retry with the error fed back. Missing tests: generate just the tests.
    """
    last_error = None
    current = prompt
    temperature = penalty = None
    for attempt in range(retries + 1):
        use_model = model
        if attempt > 0 and model is None:
            use_model = get_model("repair")  # same as solve model unless a strong one is chosen
        try:
            raw = _call_ollama(current, system, model=use_model, on_token=on_token,
                               temperature=temperature, repeat_penalty=penalty)
        except TruncatedResponse as exc:
            try:  # sometimes only the tail is missing; accept it if it still validates
                return validate_solution(parse_json_response(exc.partial), max_tests)
            except MissingTests as missing:
                try:
                    return _fill_tests(prompt, missing.result, max_tests, use_model)
                except RuntimeError:
                    pass
            except RuntimeError:
                pass
            last_error = exc
            temperature, penalty = 0.4, 1.15
            current = (
                f"{prompt}\n\nYour previous answer was too long and got cut off. "
                "Be brief: simple, short code, a ONE-sentence explanation, and at most 2 tests."
            )
            continue
        try:
            return validate_solution(parse_json_response(raw), max_tests)
        except MissingTests as missing:
            try:
                return _fill_tests(prompt, missing.result, max_tests, use_model)
            except RuntimeError as exc:
                last_error = exc
        except RuntimeError as exc:
            last_error = exc
        temperature = 0.2
        current = (
            f"{prompt}\n\nYour previous answer was rejected: {last_error}\n"
            "Return a corrected JSON object in the required format."
        )
    raise last_error


def solve_problem(problem: str, on_token=None) -> dict:
    cached = solution_cache.get(problem)
    if cached:
        return cached
    return generate_validated(problem, on_token=on_token)


def repair_solution(problem: str, previous_code: str, report: dict, tests: list[dict] | None = None) -> dict:
    """Ask the model to fix failing tests.

    If `tests` is given they are treated as the fixed specification: the model may
    only change the code, and the original tests are re-attached to the result.
    This stops the AI from "fixing" a failure by quietly rewriting the tests.
    """
    failures = [
        {
            "test": item.get("test", {}),
            "actual_output": item.get("actual_output", ""),
            "details": item.get("details", ""),
        }
        for item in report.get("results", [])
        if not item.get("passed")
    ]

    lock_note = (
        "The test cases are FIXED and must not be changed. Only fix the code. "
        "Return the same tests unchanged in the 'tests' field."
        if tests
        else "Return updated code, explanation, and test cases."
    )
    request = f"""
Original problem:
{problem}

Previous solution:
{previous_code}

Failed test results:
{json.dumps(failures, indent=2)}

Revise the solution so the failing tests pass. {lock_note}
Return the required JSON format. Do not claim success before testing.
"""
    revised = generate_validated(request, model=get_model("repair"))
    if tests:
        revised["tests"] = tests
    return revised
