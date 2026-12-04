import json
import os
import re
from github import Github, GithubException

MAX_FILE_BYTES = 200_000

def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return (slug[:70] or "python-solution")

def _settings() -> tuple[str, str, str]:
    token = os.getenv("GITHUB_TOKEN", "").strip()
    repo_name = os.getenv("GITHUB_REPO", "").strip()
    branch = os.getenv("GITHUB_BRANCH", "main").strip() or "main"
    if not token or not repo_name:
        raise RuntimeError("Set GITHUB_TOKEN and GITHUB_REPO in your .env file.")
    if "/" not in repo_name or len(repo_name.split("/")) != 2:
        raise RuntimeError("GITHUB_REPO must look like username/repository.")
    return token, repo_name, branch


def commit_files(files: dict[str, str], message: str) -> str:
    """Commit several files to the configured repo/branch as ONE commit; returns the commit URL."""
    token, repo_name, branch = _settings()
    for path, content in files.items():
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            raise RuntimeError(f"{path} is too large to upload.")
    gh = Github(token, timeout=20)
    try:
        repo = gh.get_repo(repo_name)
        try:
            ref = repo.get_git_ref(f"heads/{branch}")
            base_commit = repo.get_git_commit(ref.object.sha)
            blobs = []
            for path, content in files.items():
                blob = repo.create_git_blob(content, "utf-8")
                blobs.append({"path": path, "mode": "100644", "type": "blob", "sha": blob.sha})
            tree = repo.create_git_tree(blobs, base_commit.commit.tree)
            commit = repo.create_git_commit(message, tree, [base_commit.commit])
            ref.edit(commit.sha)
            return commit.html_url
        except GithubException as exc:
            raise RuntimeError(
                f"GitHub upload failed ({exc.status}). Check repo name, branch, and token Contents read/write permission. {exc.data}"
            ) from exc
    finally:
        gh.close()


def upload_solution(title: str, code: str, explanation: str, tests: list[dict], question: str = "") -> str:
    _settings()  # fail early with a clear message
    slug

    question_block = f"## Question\n\n{question.strip()}\n\n" if question.strip() else ""
    readme = f"""# {title}

Generated with PyPilot AI.

{question_block}## Explanation

{explanation}

## Run

```bash
python solution.py
```

Review the code before running it on your machine. This file was uploaded only after
the user approved the upload in the PyPilot AI interface.
"""
    payloads = {
        f"solutions/{slug}/solution.py": code.rstrip() + "\n",
        f"solutions/{slug}/README.md": readme,
        f"solutions/{slug}/tests.json": json.dumps(tests, indent=2, ensure_ascii=False) + "\n",
    }
    return commit_files(payloads, f"Add PyPilot solution: {title[:60]}")


def upload_assignment(name: str, items: list[dict]) -> str:
    """Publish a whole assignment in ONE commit.

    `items` is a list of {"number", "question", "title", "explanation", "code", "tests"}
    containing only solutions the caller has verified.
    """
    _settings()
    if not items:
        raise RuntimeError("There are no verified solutions to upload.")
    root = f"assignments/{_safe_slug(name)}"
    files: dict[str, str] = {}
    rows = ["| # | Title |", "|---|-------|"]
    for item in items:
        folder = f"{root}/q{item['number']:02d}-{_safe_slug(item['title'])}"
        files[f"{folder}/solution.py"] = item["code"].rstrip() + "\n"
        files[f"{folder}/tests.json"] = json.dumps(item["tests"], indent=2, ensure_ascii=False) + "\n"
        files[f"{folder}/README.md"] = (
            f"# {item['title']}\n\n## Question\n\n{item['question'].strip()}\n\n"
            f"## Explanation\n\n{item['explanation'].strip()}\n"
        )
        rows.append(f"| {item['number']} | {item['title']} |")
    files[f"{root}/README.md"] = f"# {name}\n\nGenerated with PyPilot AI. Every solution here passed its tests before upload.\n\n" + "\n".join(rows) + "\n"
    return commit_files(files, f"Add PyPilot assignment: {name[:60]} ({len(items)} solutions)")
