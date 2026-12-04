import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

MAX_CODE_BYTES = 50_000
MAX_TESTS = 10
TIMEOUT_SECONDS = 5

def code_hash(code: str, tests: list | None = None) -> str:
    """Hash the code (and optionally the tests) so approvals bind to exact content."""
    payload = code if tests is None else code + "\n--tests--\n" + json.dumps(tests, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_output(text: str) -> str:
    """Compare outputs ignoring line-ending style and trailing spaces on each line."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).strip()


def docker_available() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=4).returncode == 0
    except Exception:
        return False

def run_tests(code: str, tests: list[dict]) -> dict:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("There is no Python code to test.")
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise ValueError(f"Code is too large (maximum {MAX_CODE_BYTES} bytes).")
    if not tests or len(tests) > MAX_TESTS:
        raise ValueError(f"Provide between 1 and {MAX_TESTS} test cases.")

    # Requires Docker Desktop / Docker Engine. The code runs in a container
    # without network access and with resource limits. This is risk reduction,
    # not a perfect security boundary; do not expose this app publicly as-is.
    results = []
    with tempfile.TemporaryDirectory(prefix="pypilot_") as temp_dir:
        script_path = Path(temp_dir) / "solution.py"
        script_path.write_text(code, encoding="utf-8")

        for index, test in enumerate(tests, start=1):
            test_input = test.get("input", "")
            expected = normalize_output(str(test.get("expected_output", "")))
            if not isinstance(test_input, str) or len(test_input.encode("utf-8")) > 10_000:
                results.append({
                    "test": {"input": str(test_input)[:200], "expected_output": expected},
                    "passed": False,
                    "details": "Test input must be a string of at most 10 KB.",
                    "actual_output": "",
                })
                continue

            command = [
                "docker", "run", "--rm", "-i",
                "--network", "none",
                "--memory", "128m",
                "--cpus", "0.5",
                "--pids-limit", "32",
                "--read-only",
                "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges",
                "--user", "65534:65534",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=8m",
                "-v", f"{temp_dir}:/workspace:ro",
                "-w", "/workspace",
                "python:3.12-alpine",
                "python", "-I", "solution.py",
            ]
            try:
                proc = subprocess.run(
                    command,
                    input=test_input,
                    text=True,
                    capture_output=True,
                    timeout=TIMEOUT_SECONDS,
                    check=False,
                )
                actual = normalize_output(proc.stdout)
                if proc.returncode != 0:
                    details = (proc.stderr.strip() or f"Program exited with code {proc.returncode}")[:2000]
                    passed = False
                else:
                    passed = actual == expected
                    details = "Output matched." if passed else "Output did not match expected output."
                results.append({
                    "test": {"input": test_input, "expected_output": expected},
                    "passed": passed,
                    "details": details,
                    "actual_output": actual[:4000],
                })
            except subprocess.TimeoutExpired:
                results.append({
                    "test": {"input": test_input, "expected_output": expected},
                    "passed": False,
                    "details": f"Timed out after {TIMEOUT_SECONDS} seconds.",
                    "actual_output": "",
                })
            except FileNotFoundError:
                raise RuntimeError("Docker was not found. Install and start Docker Desktop, then try again.")

    return {
        "passed": all(item["passed"] for item in results),
        "passed_count": sum(1 for item in results if item["passed"]),
        "total_count": len(results),
        "results": results,
    }
