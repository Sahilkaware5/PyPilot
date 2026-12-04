import io
import json
import re
import zipfile


def slugify(value: str, fallback: str = "solution") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:60] or fallback


def solution_readme(title: str, explanation: str, question: str = "") -> str:
    parts = [f"# {title}", ""]
    if question:
        parts += ["## Question", "", question.strip(), ""]
    parts += ["## Explanation", "", explanation.strip(), "", "## Run", "", "```bash", "python solution.py", "```", ""]
    return "\n".join(parts)


def build_assignment_zip(questions: list[str], solutions: dict, reports: dict | None = None) -> bytes:
    """Bundle every generated assignment solution into one ZIP (solution.py, tests.json, README per question)."""
    reports = reports or {}
    buffer = io.BytesIO()
    summary = ["# Assignment solutions", "", "| # | Title | Tests |", "|---|-------|-------|"]
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, question in enumerate(questions, 1):
            sol = solutions.get(str(i))
            if not sol:
                continue
            folder = f"q{i:02d}-{slugify(sol.get('title', ''), f'question-{i}')}"
            zf.writestr(f"{folder}/solution.py", sol["code"].rstrip() + "\n")
            zf.writestr(f"{folder}/tests.json", json.dumps(sol.get("tests", []), indent=2, ensure_ascii=False) + "\n")
            zf.writestr(f"{folder}/README.md", solution_readme(sol.get("title", f"Question {i}"), sol.get("explanation", ""), question))
            rep = reports.get(str(i))
            status = f"{rep['passed_count']}/{rep['total_count']} passed" if rep else "not run"
            summary.append(f"| {i} | {sol.get('title', '')} | {status} |")
        zf.writestr("README.md", "\n".join(summary) + "\n")
    return buffer.getvalue()
