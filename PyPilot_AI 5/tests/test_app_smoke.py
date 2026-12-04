import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ai_solver
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
SOL = {"title": "Add", "explanation": "adds", "code": "print(1)",
       "tests": [{"input": "", "expected_output": "1"}]}


def test_every_page_renders(monkeypatch):
    monkeypatch.setattr(ai_solver, "solve_problem", lambda p, **kw: dict(SOL))
    monkeypatch.setattr(ai_solver, "list_models", lambda: ["qwen2.5-coder:3b", "other:1b"])
    monkeypatch.setattr(ai_solver, "ollama_online", lambda: True)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.text_area[0].set_value("add numbers").run()
    [b for b in at.button if "Generate solution" in b.label][0].click().run()
    assert not at.exception, at.exception
    assert at.session_state.active_page == "Solution Editor"
    for page in ["Test & Review", "GitHub Publishing", "Assignment Lab", "Environment", "AI Workspace"]:
        at.session_state.active_page = page
        at.run()
        assert not at.exception, (page, at.exception)


def test_bad_tests_json_is_not_applied(monkeypatch):
    monkeypatch.setattr(ai_solver, "solve_problem", lambda p, **kw: dict(SOL))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area[0].set_value("x").run()
    [b for b in at.button if "Generate solution" in b.label][0].click().run()
    tests_area = [t for t in at.text_area if t.key and t.key.startswith("tests_json_")][0]
    tests_area.set_value("not json").run()
    assert any("Tests not applied" in e.value for e in at.error)
    assert at.session_state.solution["tests"] == SOL["tests"]


def test_bulk_generate_and_publish_gating(monkeypatch):
    import assignment_solver
    monkeypatch.setattr(assignment_solver, "solve_assignment_question", lambda q, on_token=None: dict(SOL, title=q[:10]))
    monkeypatch.setattr(ai_solver, "list_models", lambda: ["a", "b"])
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state.active_page = "Assignment Lab"
    at.session_state.pdf_extracted_text = "text"
    at.session_state.assignment_questions = ["Q1 add", "Q2 sub", "Q3 mul"]
    at.run()
    [b for b in at.button if "Generate all missing" in b.label][0].click().run()
    assert not at.exception, at.exception
    assert len(at.session_state.assignment_solutions) == 3
    at.session_state.active_page = "GitHub Publishing"
    at.run()
    assert not at.exception, at.exception
    upload = [b for b in at.button if "Upload verified assignment" in b.label][0]
    assert upload.disabled  # nothing verified / not approved yet
    assert any("0 of 3 solutions are verified" in c.value for c in at.caption)
