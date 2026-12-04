import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from concurrent.futures import ThreadPoolExecutor, as_completed

import solution_cache
from ai_solver import solve_problem, repair_solution, list_models, set_model, get_model, ollama_online, set_fast_mode
from code_tester import run_tests, code_hash, docker_available
from exporter import build_assignment_zip, slugify
from github_uploader import upload_solution, upload_assignment
from pdf_processor import extract_pdf_text
from assignment_parser import extract_assignment_questions
from assignment_solver import solve_assignment_question

load_dotenv()
st.set_page_config(page_title="PyPilot AI", page_icon="🐍", layout="wide", initial_sidebar_state="expanded")


def load_theme():
    css_path = Path(__file__).with_name("pypilot_theme.css")
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


load_theme()


def init_state():
    defaults = {
        "solution": None,
        "solution_code": "",
        "solution_version": 0,
        "test_result": None,
        "tested_code_hash": None,
        "repair_attempts": 0,
        "problem_text": "",
        "last_uploaded_sha": None,
        "pdf_extracted_text": "",
        "pdf_filename": "",
        "assignment_questions": [],
        "assignment_solutions": {},
        "assignment_test_results": {},
        "active_page": "AI Workspace",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


def go(page):
    st.session_state.active_page = page


def load_solution(result, problem_text):
    st.session_state.solution = result
    st.session_state.solution_code = result["code"]
    st.session_state.solution_version += 1
    st.session_state.problem_text = problem_text
    st.session_state.test_result = None
    st.session_state.tested_code_hash = None
    st.session_state.repair_attempts = 0
    st.session_state.last_uploaded_sha = None


def current_code_and_tests():
    """The code as currently edited plus the (possibly edited) tests, and their combined hash."""
    solution = st.session_state.solution
    key = f"solution_code_{st.session_state.solution_version}"
    code = st.session_state.get(key, st.session_state.solution_code)
    tests = solution.get("tests", [])
    return code, tests, code_hash(code, tests)


def run_and_record(problem, solution):
    """Run a solution's tests; tag the report with the exact code+tests hash, and cache it if it passed."""
    report = run_tests(solution["code"], solution["tests"])
    report["hash"] = code_hash(solution["code"], solution["tests"])
    if report["passed"]:
        solution_cache.put(problem, solution)
    return report


def status_pill(label, state="ok"):
    css = "status-ok" if state == "ok" else "status-muted"
    st.markdown(f'<span class="status-pill {css}"><span class="status-dot"></span>{label}</span>', unsafe_allow_html=True)


def section_heading(kicker, title, description):
    st.markdown(f'<div class="section-heading"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{description}</p></div>', unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.markdown('''<div class="sidebar-brand"><div class="brand-mark">&lt;/&gt;</div><div><div class="brand-name">PyPilot AI</div><div class="brand-caption">DEVELOPMENT WORKSPACE</div></div></div>''', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-label">WORKSPACE</div>', unsafe_allow_html=True)
        pages = [
            ("AI Workspace", "✧", "Solve Python tasks"),
            ("Assignment Lab", "▤", "Import and solve PDFs"),
            ("Solution Editor", "⌘", "Review generated code"),
            ("Test & Review", "◇", "Run Docker tests"),
            ("GitHub Publishing", "⌁", "Publish with approval"),
        ]
        for page, icon, hint in pages:
            active = st.session_state.active_page == page
            if st.button(f"{icon}   {page}", key=f"nav_{page}", use_container_width=True, type="primary" if active else "secondary"):
                go(page)
                st.rerun()
        st.markdown('<div class="sidebar-label sidebar-label-lower">ENVIRONMENT</div>', unsafe_allow_html=True)
        if st.button("⚙   Environment status", key="nav_settings", use_container_width=True, type="primary" if st.session_state.active_page == "Environment" else "secondary"):
            go("Environment")
            st.rerun()
        st.markdown('<div class="sidebar-label sidebar-label-lower">AI SETTINGS</div>', unsafe_allow_html=True)
        fast = st.toggle("⚡ Fast mode", value=False, key="fast_mode", help="Shorter explanations, 2-3 tests, smaller output limit. Noticeably quicker on small machines.")
        set_fast_mode(fast)
        models = list_models()
        if models:
            def picker(label, role, help_text, allow_same=False):
                current = os.getenv({"solve": "OLLAMA_MODEL", "repair": "OLLAMA_REPAIR_MODEL", "detect": "OLLAMA_DETECT_MODEL"}[role], "").strip()
                options = (["(same as solve model)"] if allow_same else []) + models
                if current and current not in options:
                    options.insert(1 if allow_same else 0, current)
                value = current if current else (options[0] if allow_same else get_model())
                if value not in options:
                    options.insert(0, value)
                chosen = st.selectbox(label, options, index=options.index(value), key=f"picker_{role}", help=help_text)
                new = "" if chosen.startswith("(same") else chosen
                if new != current:
                    set_model(new, role)
                    st.rerun()
            picker("Solve model", "solve", "Writes the solutions.")
            picker("Strong model for repairs", "repair", "Used only when tests fail. Pick a bigger model (e.g. qwen2.5-coder:7b or 14b) so hard problems get a second chance from a smarter model.", allow_same=True)
            picker("Question-detection model", "detect", "Reads your PDF. A small fast model is enough.", allow_same=True)
        else:
            st.caption("Start Ollama to choose models.")
        st.markdown('<div class="sidebar-bottom">Local-first Python assistant<br/>Your code stays on this machine.</div>', unsafe_allow_html=True)


render_sidebar()


def render_topbar():
    model = get_model()
    st.markdown(f'''<div class="topbar"><div><div class="topbar-kicker">PYTHON DEVELOPMENT WORKSPACE</div><div class="topbar-title">{st.session_state.active_page}</div></div><div class="topbar-right"><span class="live-dot"></span><span>LOCAL AI</span><span class="model-chip">{model}</span></div></div>''', unsafe_allow_html=True)


render_topbar()

# ------------------------------ AI WORKSPACE ------------------------------
if st.session_state.active_page == "AI Workspace":
    st.markdown('''<div class="hero-shell"><div class="hero-brand-row"><div class="hero-brand-left"><div class="hero-logo">&lt;/&gt;</div><div><div class="hero-brand-title">PyPilot AI</div><div class="hero-brand-subtitle">PYTHON DEVELOPMENT WORKSPACE</div></div></div><div class="hero-local-badge"><span></span> Local AI</div></div><div class="hero-divider"></div><div class="hero-copy"><div class="hero-eyebrow">YOUR AI-POWERED CODING PARTNER</div><h1>What are we building today?</h1><p>Describe a problem or import an assignment to start.</p></div></div>''', unsafe_allow_html=True)
    problem = st.text_area("Describe your Python task", placeholder="Describe your Python task...", height=170, key="problem_input", label_visibility="collapsed")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown('<div class="input-meta">PYTHON <span>·</span> OLLAMA</div>', unsafe_allow_html=True)
    with c2:
        if st.button("✧  Generate solution", type="primary", use_container_width=True, disabled=not problem.strip(), key="home_generate"):
            live = st.empty()
            with st.spinner("Generating your Python solution..."):
                try:
                    result = solve_problem(problem.strip(), on_token=lambda n: live.caption(f"Writing solution... {n:,} characters"))
                    load_solution(result, problem.strip())
                    go("Solution Editor")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not generate a solution: {exc}")
    st.markdown('<div class="feature-grid">', unsafe_allow_html=True)
    cards = st.columns(3)
    features = [
        ("▤", "Assignments", "PDF import", "cyan", "Assignment Lab"),
        ("◇", "Test code", "Docker tests", "violet", "Test & Review"),
        ("⌁", "Publish", "Approval required", "mint", "GitHub Publishing"),
    ]
    for col, (icon, title, desc, tone, page) in zip(cards, features):
        with col:
            st.markdown(f'<div class="feature-card"><div class="feature-icon {tone}">{icon}</div><div class="feature-title">{title}</div><div class="feature-description">{desc}</div></div>', unsafe_allow_html=True)
            if st.button(f"Open {title} →", key=f"feature_{page}", use_container_width=True):
                go(page)
                st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<div class="safety-note"> <span>ⓘ</span> Review AI-generated code before using it. Docker testing reduces risk but is not a perfect sandbox.</div>', unsafe_allow_html=True)

# ------------------------------ ASSIGNMENT LAB ------------------------------
elif st.session_state.active_page == "Assignment Lab":
    section_heading("DOCUMENT WORKFLOW", "Assignment Lab", "Import a PDF, extract its content, and generate solutions for detected programming questions.")
    with st.container(border=True):
        st.markdown("#### Upload assignment PDF")
        uploaded_pdf = st.file_uploader("Choose a PDF file", type=["pdf"], key="pdf_upload", help="Upload assignment requirements or programming questions.")
        if uploaded_pdf is not None:
            st.caption(f"Selected: {uploaded_pdf.name} · {uploaded_pdf.size / 1024:.1f} KB")
            if st.button("Extract PDF text", type="primary", key="extract_pdf"):
                with st.spinner("Extracting text from your PDF..."):
                    try:
                        data = extract_pdf_text(uploaded_pdf.getvalue())
                        st.session_state.pdf_extracted_text = data["text"]
                        st.session_state.pdf_filename = uploaded_pdf.name
                        st.session_state.assignment_questions = []
                        st.session_state.assignment_solutions = {}
                        st.session_state.assignment_test_results = {}
                        st.success(f"Extracted {data['character_count']:,} characters from {data['page_count']} pages.")
                    except Exception as exc:
                        st.error(f"Could not process this PDF: {exc}")
    if st.session_state.pdf_extracted_text:
        st.markdown("### Extracted document")
        a, b = st.columns([2, 1])
        with a:
            st.markdown(f"**{st.session_state.pdf_filename or 'Uploaded PDF'}**")
            st.caption("Text extraction completed. Review the content before detecting questions.")
        with b:
            if st.button("Detect assignment questions", type="primary", use_container_width=True):
                bar = st.progress(0, text="Detecting programming questions...")
                with st.spinner("Detecting programming questions..."):
                    try:
                        st.session_state.assignment_questions = extract_assignment_questions(
                            st.session_state.pdf_extracted_text,
                            progress=lambda done, total: bar.progress(done / total, text=f"Analysing part {done} of {total}..."),
                        )
                        st.session_state.assignment_solutions = {}
                        st.session_state.assignment_test_results = {}
                    except Exception as exc:
                        st.error(f"Question detection failed: {exc}")
        with st.expander("Preview extracted text", expanded=False):
            st.text_area("Extracted text", value=st.session_state.pdf_extracted_text[:12000], height=240, disabled=True, key="pdf_text_preview")
        questions = st.session_state.assignment_questions
        if questions:
            st.markdown(f"### Detected questions <span class='inline-count'>{len(questions)}</span>", unsafe_allow_html=True)
            solutions = st.session_state.assignment_solutions
            reports = st.session_state.assignment_test_results
            x, y = st.columns(2)
            with x:
                if st.button("Generate all missing solutions", type="primary", use_container_width=True):
                    progress = st.progress(0, text="Generating solutions...")
                    failures, generated = [], 0
                    todo = [(i, q) for i, q in enumerate(questions, 1) if str(i) not in solutions]
                    skipped = len(questions) - len(todo)
                    workers = int(os.getenv("PYPILOT_WORKERS", "2"))
                    done = 0
                    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                        futures = {pool.submit(solve_assignment_question, q): i for i, q in todo}
                        for fut in as_completed(futures):
                            i = futures[fut]
                            try:
                                solutions[str(i)] = fut.result()
                                reports.pop(str(i), None)
                                generated += 1
                            except Exception as exc:
                                failures.append(f"Question {i}: {exc}")
                            done += 1
                            progress.progress(done / max(len(todo), 1), text=f"Generated {done} of {len(todo)}...")
                    st.success(f"Generated {generated}; already available {skipped}; failed {len(failures)}.")
                    for failure in failures:
                        st.error(failure)
            with y:
                if st.button("Test all generated solutions", use_container_width=True):
                    available = [(qid, solutions[qid]) for qid in map(str, range(1, len(questions) + 1)) if qid in solutions]
                    if not available:
                        st.warning("Generate solutions first.")
                    else:
                        progress = st.progress(0)
                        passed = failed = errors = 0
                        for i, (qid, solution) in enumerate(available, 1):
                            try:
                                report = run_and_record(questions[int(qid) - 1], solution)
                                reports[qid] = report
                                passed += int(bool(report["passed"]))
                                failed += int(not report["passed"])
                            except Exception as exc:
                                errors += 1
                                st.error(f"Question {qid}: {exc}")
                            progress.progress(i / len(available))
                        st.info(f"Completed: {passed} question(s) passed, {failed} failed, {errors} testing errors.")
            if solutions:
                st.download_button(
                    "⬇  Download all solutions (.zip)",
                    data=build_assignment_zip(questions, solutions, reports),
                    file_name=f"{slugify(st.session_state.pdf_filename.rsplit('.', 1)[0] or 'assignment')}-solutions.zip",
                    mime="application/zip",
                    use_container_width=True,
                )
            for i, question in enumerate(questions, 1):
                qid = str(i)
                with st.expander(f"Question {i}  ·  {'Solution ready' if qid in solutions else 'Not generated'}", expanded=False):
                    st.write(question)
                    if st.button("Generate solution", key=f"assignment_generate_{i}", type="primary", disabled=qid in solutions):
                        with st.spinner(f"Generating solution for question {i}..."):
                            try:
                                solutions[qid] = solve_assignment_question(question)
                                reports.pop(qid, None)
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Generation failed: {exc}")
                    solution = solutions.get(qid)
                    if solution:
                        st.markdown(f"**{solution.get('title', 'Python solution')}**")
                        st.write(solution.get("explanation", ""))
                        st.code(solution["code"], language="python")
                        st.caption(f"{len(solution.get('tests', []))} test case(s)")
                        if st.button("Open in Solution Editor (repair, edit, publish)", key=f"assignment_edit_{i}"):
                            load_solution(solution, question)
                            go("Solution Editor")
                            st.rerun()
                        if st.button("Run tests", key=f"assignment_test_{i}"):
                            with st.spinner("Running Docker tests..."):
                                try:
                                    reports[qid] = run_and_record(question, solution)
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Testing failed: {exc}")
                        report = reports.get(qid)
                        if report:
                            st.write(f"Passed {report['passed_count']} of {report['total_count']} tests")
                            for n, item in enumerate(report["results"], 1):
                                with st.expander(f"Test {n}: {'PASS' if item['passed'] else 'FAIL'}"):
                                    st.write("Input")
                                    st.code(item["test"].get("input", ""))
                                    st.write("Expected output")
                                    st.code(item["test"].get("expected_output", ""))
                                    st.write("Details")
                                    st.write(item.get("details", ""))
        else:
            st.info("No questions detected yet. Select Detect assignment questions to continue.")
    else:
        st.markdown('<div class="empty-state"><div class="empty-state-icon">▤</div><h3>Your assignment workspace</h3><p>Upload a PDF to extract its text and identify programming questions.</p></div>', unsafe_allow_html=True)

# ------------------------------ SOLUTION EDITOR ------------------------------
elif st.session_state.active_page == "Solution Editor":
    section_heading("CODE WORKSPACE", "Solution Editor", "Review, refine, and prepare your AI-generated Python solution.")
    solution = st.session_state.solution
    if not solution:
        st.markdown('<div class="empty-state"><div class="empty-state-icon">⌘</div><h3>No solution generated yet</h3><p>Start in AI Workspace to describe a Python problem and generate a solution.</p></div>', unsafe_allow_html=True)
        if st.button("Go to AI Workspace", type="primary"):
            go("AI Workspace")
            st.rerun()
    else:
        left, right = st.columns([1.4, 1])
        with left:
            st.markdown(f"### {solution.get('title', 'Python solution')}")
            st.markdown(solution.get("explanation", ""))
        with right:
            status_pill("AI GENERATED", "ok")
            st.markdown(f"<div class='mini-stat'><strong>{len(solution.get('tests', []))}</strong><span>TEST CASES</span></div>", unsafe_allow_html=True)
        editor_key = f"solution_code_{st.session_state.solution_version}"
        edited_code = st.text_area("Python source code", value=st.session_state.solution_code, height=430, key=editor_key)
        st.session_state.solution_code = edited_code
        st.session_state.solution["code"] = edited_code
        _, _, current_hash = current_code_and_tests()
        if st.session_state.tested_code_hash and st.session_state.tested_code_hash != current_hash:
            st.warning("The code or tests changed since the last test run. Run tests again before publishing.")
        with st.expander("Test cases (editable)"):
            st.caption('A JSON list of {"input": "...", "expected_output": "..."} objects. Add your own cases to make verification stronger.')
            tests_key = f"tests_json_{st.session_state.solution_version}"
            raw_tests = st.text_area("Tests JSON", value=json.dumps(solution.get("tests", []), indent=2), height=240, key=tests_key, label_visibility="collapsed")
            try:
                parsed = json.loads(raw_tests)
                if (not isinstance(parsed, list) or not 1 <= len(parsed) <= 10
                        or any(not isinstance(t, dict) or not isinstance(t.get("input", ""), str) or not isinstance(t.get("expected_output", ""), str) for t in parsed)):
                    raise ValueError("Provide 1 to 10 objects with string 'input' and 'expected_output'.")
                st.session_state.solution["tests"] = parsed
            except (ValueError, json.JSONDecodeError) as exc:
                st.error(f"Tests not applied: {exc}")
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button("⬇  Download solution.py", data=edited_code.rstrip() + "\n", file_name=f"{slugify(solution.get('title', 'solution'))}.py", mime="text/x-python", use_container_width=True)
        with dl2:
            if st.button("Open Test & Review", type="primary", use_container_width=True):
                go("Test & Review")
                st.rerun()

# ------------------------------ TEST & REVIEW ------------------------------
elif st.session_state.active_page == "Test & Review":
    section_heading("VERIFICATION", "Test & Review", "Execute generated test cases in isolated Docker containers and inspect every result.")
    solution = st.session_state.solution
    if not solution:
        st.info("Generate a solution before running tests.")
        if st.button("Go to AI Workspace", type="primary"):
            go("AI Workspace")
            st.rerun()
    else:
        code, tests, current_hash = current_code_and_tests()
        m1, m2, m3 = st.columns(3)
        report = st.session_state.test_result
        m1.metric("Test cases", len(tests))
        m2.metric("Passed", report.get("passed_count", 0) if report and st.session_state.tested_code_hash == current_hash else "—")
        m3.metric("Failed", report.get("total_count", 0) - report.get("passed_count", 0) if report and st.session_state.tested_code_hash == current_hash else "—")
        st.code(code, language="python")
        if st.button("▶  Run tests in Docker", type="primary", disabled=not code.strip()):
            with st.spinner("Running tests in isolated Docker containers..."):
                try:
                    report = run_tests(code, tests)
                    if report["passed"] and st.session_state.problem_text:
                        solution_cache.put(st.session_state.problem_text, {**solution, "code": code, "tests": tests})
                    st.session_state.test_result = report
                    st.session_state.tested_code_hash = current_hash
                    st.rerun()
                except Exception as exc:
                    st.session_state.test_result = None
                    st.session_state.tested_code_hash = None
                    st.error(f"Testing could not run: {exc}")
        report = st.session_state.test_result
        if report and st.session_state.tested_code_hash == current_hash:
            if report["passed"]:
                st.success(f"All tests passed: {report['passed_count']}/{report['total_count']}.")
            else:
                st.error(f"Some tests failed: {report['passed_count']}/{report['total_count']} passed.")
            for i, item in enumerate(report["results"], 1):
                with st.expander(f"Test {i}  ·  {'PASS' if item['passed'] else 'FAIL'}"):
                    a, b = st.columns(2)
                    with a:
                        st.caption("INPUT")
                        st.code(item["test"].get("input", "") or "(empty input)")
                        st.caption("EXPECTED OUTPUT")
                        st.code(item["test"].get("expected_output", "") or "(empty output)")
                    with b:
                        st.caption("ACTUAL OUTPUT")
                        st.code(item.get("actual_output", "") or "(empty output)")
                        if not item["passed"]:
                            st.caption(item.get("details", "Test failed."))
            if not report["passed"] and st.session_state.repair_attempts < 2:
                st.caption("Repairs change only the code. Your tests stay fixed, so the AI cannot pass by rewriting them.")
                if st.button(f"✧  Ask AI to fix failed tests ({st.session_state.repair_attempts}/2 repairs used)"):
                    with st.spinner("Repairing the solution..."):
                        try:
                            revised = repair_solution(st.session_state.problem_text, code, report, tests=tests)
                            attempts = st.session_state.repair_attempts
                            load_solution(revised, st.session_state.problem_text)
                            st.session_state.repair_attempts = attempts + 1
                            go("Solution Editor")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Repair failed: {exc}")
            elif not report["passed"]:
                st.info("Repair limit reached. Edit the code manually or generate a new solution.")
        else:
            st.caption("Run tests to produce a fresh verification report for this exact code version.")

# ------------------------------ GITHUB PUBLISHING ------------------------------
elif st.session_state.active_page == "GitHub Publishing":
    section_heading("RELEASE WORKFLOW", "GitHub Publishing", "Publish only after successful verification and your explicit approval.")
    solution = st.session_state.solution
    if not solution:
        st.info("Generate and test a solution before publishing.")
    else:
        code, _, current_hash = current_code_and_tests()
        report = st.session_state.test_result
        verified = bool(report and report.get("passed") and st.session_state.tested_code_hash == current_hash)
        token_ok = bool(os.getenv("GITHUB_TOKEN"))
        repo_ok = bool(os.getenv("GITHUB_REPO"))
        a, b, c = st.columns(3)
        with a:
            status_pill("TOKEN CONFIGURED" if token_ok else "TOKEN MISSING", "ok" if token_ok else "muted")
            st.caption("GitHub credential")
        with b:
            status_pill("REPOSITORY SET" if repo_ok else "REPOSITORY MISSING", "ok" if repo_ok else "muted")
            st.caption("Destination repository")
        with c:
            status_pill("TESTS PASSED" if verified else "NOT VERIFIED", "ok" if verified else "muted")
            st.caption("Current code version")
        st.markdown("### Review and approval")
        st.code(code, language="python")
        approval = st.checkbox("I reviewed this code and explicitly approve uploading it to my configured GitHub repository.", key=f"approve_upload_{st.session_state.solution_version}")
        can_upload = token_ok and repo_ok and verified and approval
        if st.button("↗  Upload approved solution", type="primary", disabled=not can_upload):
            with st.spinner("Uploading approved solution to GitHub..."):
                try:
                    url = upload_solution(solution.get("title", "Python solution"), code, solution.get("explanation", ""), solution.get("tests", []), st.session_state.problem_text)
                    st.success("Upload completed.")
                    st.markdown(f"[Open the GitHub commit]({url})")
                    st.session_state.last_uploaded_sha = current_hash
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")
        if not can_upload:
            st.caption("Publishing unlocks only when credentials are configured, every test passes for the current code, and approval is checked.")

    # ---- whole-assignment publishing (one commit) ----
    questions = st.session_state.assignment_questions
    sols = st.session_state.assignment_solutions
    reps = st.session_state.assignment_test_results
    if questions and sols:
        st.markdown("---")
        st.markdown("### Publish the whole assignment")
        verified_items = []
        for i, q in enumerate(questions, 1):
            sol, rep_ = sols.get(str(i)), reps.get(str(i))
            if sol and rep_ and rep_.get("passed") and rep_.get("hash") == code_hash(sol["code"], sol["tests"]):
                verified_items.append({"number": i, "question": q, "title": sol.get("title", f"Question {i}"),
                                       "explanation": sol.get("explanation", ""), "code": sol["code"], "tests": sol["tests"]})
        st.caption(f"{len(verified_items)} of {len(questions)} solutions are verified (tests passed on the current code) and will be included in a single commit. Unverified ones are skipped.")
        default_name = (st.session_state.pdf_filename or "assignment").rsplit(".", 1)[0]
        name = st.text_input("Folder name in the repository", value=default_name, key="assignment_folder")
        ok = bool(os.getenv("GITHUB_TOKEN")) and bool(os.getenv("GITHUB_REPO")) and bool(verified_items) and bool(name.strip())
        approve_all = st.checkbox(f"I reviewed these {len(verified_items)} solutions and approve uploading them to my configured GitHub repository.", key="approve_assignment")
        if st.button("↗  Upload verified assignment (one commit)", type="primary", disabled=not (ok and approve_all)):
            with st.spinner("Uploading..."):
                try:
                    url = upload_assignment(name.strip(), verified_items)
                    st.success(f"Uploaded {len(verified_items)} solutions in one commit.")
                    st.markdown(f"[Open the GitHub commit]({url})")
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

# ------------------------------ ENVIRONMENT ------------------------------
elif st.session_state.active_page == "Environment":
    section_heading("SYSTEM CONFIGURATION", "Environment status", "A local-first overview of the tools and credentials configured for this workspace.")
    docker_ok = docker_available()
    online = ollama_online()
    installed = list_models()
    rows = [
        ("AI engine", "Ollama · running" if online else "Ollama not reachable. Start it with: ollama serve", online),
        ("AI model", f"{get_model()}" + ("" if get_model() in installed else f"  (not installed. Run: ollama pull {get_model()})"), get_model() in installed),
        ("GitHub token", "Configured" if os.getenv("GITHUB_TOKEN") else "Missing", bool(os.getenv("GITHUB_TOKEN"))),
        ("GitHub repository", os.getenv("GITHUB_REPO") or "Not configured", bool(os.getenv("GITHUB_REPO"))),
        ("Docker engine", "Available" if docker_ok else "Not available. Start Docker Desktop", docker_ok),
    ]
    for label, value, ok in rows:
        with st.container(border=True):
            left, right = st.columns([2, 1])
            with left:
                st.markdown(f"**{label}**")
                st.caption(value)
            with right:
                status_pill("READY" if ok else "CHECK CONFIGURATION", "ok" if ok else "muted")
    with st.container(border=True):
        l, r = st.columns([2, 1])
        with l:
            st.markdown("**Verified-solutions cache**")
            st.caption(f"{solution_cache.count()} verified solution(s) saved. Repeat questions are answered instantly.")
        with r:
            if st.button("Clear cache", key="clear_cache"):
                solution_cache.clear()
                st.rerun()
    st.info("Secrets are read from your local .env file. Their values are never displayed in this interface.")

st.markdown('<div class="app-footer">PYPILOT AI <span>·</span> LOCAL-FIRST PYTHON DEVELOPMENT <span>·</span> REVIEW GENERATED CODE BEFORE USE</div>', unsafe_allow_html=True)
