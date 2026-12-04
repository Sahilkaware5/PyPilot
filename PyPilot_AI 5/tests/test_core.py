import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ai_solver
import assignment_parser
from code_tester import code_hash, normalize_output
from exporter import build_assignment_zip, slugify

GOOD = {"title": "Add", "explanation": "adds", "code": "print(sum(map(int, input().split())))",
        "tests": [{"input": "1 2\n", "expected_output": "3"}]}


def test_parse_json_with_fences_and_prose():
    assert ai_solver.parse_json_response('```json\n{"a": 1}\n```') == {"a": 1}
    assert ai_solver.parse_json_response('Sure! {"a": 1} hope it helps') == {"a": 1}
    with pytest.raises(RuntimeError):
        ai_solver.parse_json_response("no json here")


def test_validate_rejects_syntax_error_and_bad_tests():
    bad = dict(GOOD, code="print(")
    with pytest.raises(RuntimeError, match="syntax"):
        ai_solver.validate_solution(bad)
    with pytest.raises(RuntimeError):
        ai_solver.validate_solution(dict(GOOD, tests="not a list"))


def test_generate_retries_once(monkeypatch):
    replies = iter(["not json", json.dumps(GOOD)])
    monkeypatch.setattr(ai_solver, "_call_ollama", lambda p, s=None, **kw: next(replies))
    assert ai_solver.solve_problem("x")["title"] == "Add"


def test_repair_keeps_original_tests(monkeypatch):
    changed = dict(GOOD, tests=[{"input": "1 2\n", "expected_output": "999"}])
    monkeypatch.setattr(ai_solver, "_call_ollama", lambda p, s=None, **kw: json.dumps(changed))
    locked = GOOD["tests"]
    out = ai_solver.repair_solution("p", "code", {"results": []}, tests=locked)
    assert out["tests"] == locked


def test_chunking_and_dedupe():
    text = "\n\n".join(f"Q{i}. Write a program number {i}." + " filler" * 120 for i in range(1, 30))
    chunks = assignment_parser.split_chunks(text)
    assert len(chunks) > 1 and all(len(c) <= assignment_parser.CHUNK_CHARS for c in chunks)
    assert assignment_parser.dedupe_questions(["Q1. Add two numbers", "q1 add two numbers", "Q2. Reverse"]) == \
        ["Q1. Add two numbers", "Q2. Reverse"]


def test_extract_questions_covers_whole_document(monkeypatch):
    text = "\n\n".join(f"Q{i}. Write a program number {i}." + " filler" * 120 for i in range(1, 30))
    def fake(prompt, system=None, **kw):
        import re
        nums = sorted(set(re.findall(r"Q(\d+)\. Write a program", prompt)), key=int)
        return json.dumps({"questions": [f"Q{n}. Write a program number {n}." for n in nums]})
    monkeypatch.setattr(assignment_parser, "_call_ollama", fake)
    qs = assignment_parser.extract_assignment_questions(text)
    assert len(qs) == 29


def test_normalize_output_and_hash():
    assert normalize_output("a  \r\nb\n\n") == "a\nb"
    assert code_hash("x") != code_hash("x", [{"input": "", "expected_output": ""}])


def test_zip_export():
    data = build_assignment_zip(["Q1 text"], {"1": GOOD}, {"1": {"passed_count": 1, "total_count": 1}})
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "q01-add/solution.py" in names and "README.md" in names
    assert slugify("Hello, World!") == "hello-world"


# ---------- v2.1: streaming, model roles, cache, bulk publish ----------
import solution_cache
import github_uploader


class _FakeResp:
    def __init__(self, lines): self.lines = lines
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __iter__(self): return iter(self.lines)


def test_streaming_assembles_chunks(monkeypatch):
    lines = [json.dumps({"response": '{"a":'}).encode() + b"\n",
             json.dumps({"response": ' 1}', "done": True, "eval_count": 5, "eval_duration": 10**9}).encode() + b"\n"]
    seen = []
    monkeypatch.setattr(ai_solver.urllib.request, "urlopen", lambda req, timeout=0: _FakeResp(lines))
    out = ai_solver._call_ollama("p", on_token=seen.append)
    assert out == '{"a": 1}' and seen[-1] == len(out)


def test_model_roles(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "small")
    monkeypatch.delenv("OLLAMA_REPAIR_MODEL", raising=False)
    assert ai_solver.get_model("repair") == "small"
    ai_solver.set_model("big", "repair")
    assert ai_solver.get_model("repair") == "big" and ai_solver.get_model() == "small"
    ai_solver.set_model("", "repair")
    assert ai_solver.get_model("repair") == "small"


def test_repair_uses_strong_model(monkeypatch):
    used = []
    monkeypatch.setenv("OLLAMA_REPAIR_MODEL", "big")
    monkeypatch.setattr(ai_solver, "_call_ollama", lambda p, s=None, model=None, on_token=None, **kw: used.append(model) or json.dumps(GOOD))
    ai_solver.repair_solution("p", "c", {"results": []}, tests=GOOD["tests"])
    assert used == ["big"]


def test_fast_mode_changes_prompt():
    ai_solver.set_fast_mode(True)
    try:
        assert "ONE short sentence" in ai_solver.system_prompt()
    finally:
        ai_solver.set_fast_mode(False)
    assert "concise explanation" in ai_solver.system_prompt()


def test_cache_hit_skips_model(monkeypatch):
    solution_cache.put("add two numbers", GOOD)
    monkeypatch.setattr(ai_solver, "_call_ollama", lambda *a, **k: (_ for _ in ()).throw(AssertionError("model called")))
    assert ai_solver.solve_problem("Add   two NUMBERS")["title"] == "Add"
    assert solution_cache.clear() == 1


def test_upload_assignment_is_one_commit(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "t"); monkeypatch.setenv("GITHUB_REPO", "me/repo")
    calls = []
    monkeypatch.setattr(github_uploader, "commit_files", lambda files, msg: calls.append((files, msg)) or "http://c")
    items = [{"number": i, "question": f"Q{i}", "title": f"Sol {i}", "explanation": "e", "code": "print(1)", "tests": []} for i in (1, 2)]
    assert github_uploader.upload_assignment("My HW 1", items) == "http://c"
    files, msg = calls[0]
    assert len(calls) == 1 and "assignments/my-hw-1/q01-sol-1/solution.py" in files and "assignments/my-hw-1/README.md" in files
    with pytest.raises(RuntimeError):
        github_uploader.upload_assignment("x", [])


# ---------- truncation / lenient JSON ----------
def test_truncated_json_is_repaired():
    cut = '{"title": "Add", "explanation": "adds", "code": "print(1)", "tests": [{"input": "", "expected_output": "1"'
    parsed = ai_solver.parse_json_response(cut)
    assert parsed["code"] == "print(1)" and parsed["tests"][0]["expected_output"] == "1"


def test_raw_newlines_in_strings_are_accepted():
    raw = '{"title": "t", "explanation": "e", "code": "a = 1\nprint(a)", "tests": []}'.replace("\\n", "\n")
    assert "print(a)" in ai_solver.parse_json_response(raw)["code"]


def test_truncation_retries_calmer_not_bigger(monkeypatch):
    calls = []

    def fake(prompt, system=None, model=None, on_token=None, num_predict=None, temperature=None, repeat_penalty=None):
        calls.append((num_predict, temperature, repeat_penalty, model))
        if len(calls) == 1:
            raise ai_solver.TruncatedResponse('{"title": "x", "explanation": "e", "code": "print(', 3072)
        return json.dumps(GOOD)

    monkeypatch.setattr(ai_solver, "_call_ollama", fake)
    monkeypatch.setenv("OLLAMA_MODEL", "small")
    monkeypatch.setenv("OLLAMA_REPAIR_MODEL", "big")
    assert ai_solver.solve_problem("x")["title"] == "Add"
    assert calls[0][0] is None                      # no inflated budget
    assert calls[1][1:] == (0.4, 1.15, "big")      # calmer sampling + escalates to the strong model


# ---------- the four failures reported on a real assignment ----------
BROKEN_FSTRING = 'name = input()\nprint(f"Hello:\n{name}")\nprint(f"Bye,\n{name}!")'  # real line breaks inside f-strings


def test_unterminated_fstring_is_repaired():
    fixed = ai_solver.repair_string_newlines(BROKEN_FSTRING)
    compile(fixed, "x", "exec")
    out = ai_solver.validate_solution(dict(GOOD, code=BROKEN_FSTRING))
    assert "\\n{name}" in out["code"]


def test_repair_leaves_good_and_unfixable_code_alone():
    assert ai_solver.repair_string_newlines("print(1)") == "print(1)"
    broken = "def f(:\n    pass"
    assert ai_solver.repair_string_newlines(broken) == broken


def test_too_many_tests_are_trimmed_not_rejected():
    many = [{"input": str(i), "expected_output": str(i)} for i in range(9)]
    out = ai_solver.validate_solution(dict(GOOD, tests=many), max_tests=5)
    assert len(out["tests"]) == 5


def test_sloppy_tests_are_coerced_or_dropped():
    tests = [{"input": 5, "expected_output": 10}, {"input": ["a", "b"], "expected_output": None}, "junk", {"input": {"x": 1}}]
    out = ai_solver.validate_solution(dict(GOOD, tests=tests))
    assert out["tests"] == [{"input": "5", "expected_output": "10"}, {"input": "a\nb", "expected_output": ""}]


def test_missing_tests_are_generated_separately(monkeypatch):
    replies = iter([json.dumps(dict(GOOD, tests=[])), json.dumps({"tests": [{"input": "1 2\n", "expected_output": "3"}]})])
    monkeypatch.setattr(ai_solver, "_call_ollama", lambda *a, **k: next(replies))
    out = ai_solver.solve_problem("add")
    assert out["tests"] == [{"input": "1 2\n", "expected_output": "3"}]


def test_assignment_solver_trims_to_five(monkeypatch):
    import assignment_solver
    many = [{"input": str(i), "expected_output": str(i)} for i in range(8)]
    monkeypatch.setattr(ai_solver, "_call_ollama", lambda *a, **k: json.dumps(dict(GOOD, tests=many)))
    assert len(assignment_solver.solve_assignment_question("Q")["tests"]) == 5
