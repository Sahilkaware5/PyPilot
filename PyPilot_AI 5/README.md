# PyPilot AI

PyPilot AI is a local-first Python development workspace built with Streamlit and Ollama. It can generate Python solutions, process PDF assignments, run generated test cases in Docker, request limited AI repairs, and publish code to GitHub only after successful tests and explicit user approval.

## Features

- Local AI solution generation through Ollama.
- PDF text extraction and programming-question detection.
- Individual and bulk assignment solution generation.
- Editable Python solution review.
- Docker-based test execution through the existing isolated runner.
- Up to two AI repair attempts after failed tests.
- GitHub publishing gated by passing tests, matching tested-code hash, configured credentials, and explicit approval.
- Environment status page that never displays secret values.
- Responsive dark workspace UI with cyan and violet accents.

## What's new in v2

- **Whole-document question detection**: long PDFs are analysed in overlapping chunks (previously only the first 6,000 characters were read), with duplicate removal.
- **Tamper-proof repairs**: "Ask AI to fix" can only change the code. Your tests stay fixed, so the AI can't pass by rewriting them.
- **Editable tests**: add your own cases in the Solution Editor. Publishing is bound to the exact code *and* tests that passed.
- **More reliable generation**: tolerant JSON parsing, syntax check of generated code, and one automatic retry with the error fed back to the model.
- **Assignment Lab upgrades**: progress bar while detecting, one-click "Download all solutions (.zip)", and "Open in Solution Editor" per question (repair, edit, publish).
- **Model picker** in the sidebar, plus clearer Ollama/Docker status on the Environment page.
- **Fairer test comparison**: ignores line-ending style and trailing spaces.
- **Automated tests**: `pip install -r requirements-dev.txt` then `python -m pytest tests`.

## If a question fails to generate

Small models make a few predictable mistakes, and PyPilot now handles them automatically:

- Real line breaks inside `print(f"...\n...")` (an "unterminated f-string" error) are repaired.
- Too many tests are trimmed; malformed ones are dropped; missing ones are generated in a short second call.
- If the answer is cut off (usually the model looping), the retry uses calmer sampling, asks for shorter code, and switches to your **Strong model for repairs** if you set one.
- Anything that still fails is listed; click **Generate all missing solutions** again to retry only those.

## Speed and model tips

- **Fast mode** (sidebar toggle): one-sentence explanations, 2-3 tests, smaller output limit.
- **Live progress**: generation streams, so you see characters arriving instead of a frozen spinner.
- **Verified cache**: any solution whose tests pass is saved in `.pypilot_cache/`. Asking the same question again is instant, and a known-bad answer is never cached.
- **Parallel bulk generation**: "Generate all missing solutions" uses 2 workers by default (`PYPILOT_WORKERS`). Ollama only runs requests truly in parallel if you start it with `OLLAMA_NUM_PARALLEL=2`; otherwise they queue, which is harmless.
- **Two-tier models**: keep a small model for solving and set a bigger one under "Strong model for repairs". Easy questions stay fast, and only failures pay for the slower model.
  - 8 GB RAM: `qwen2.5-coder:3b` (solve), stay on it for repairs.
  - 16 GB RAM: add `qwen2.5-coder:7b` for repairs.
  - 32 GB RAM or a good GPU: `qwen2.5-coder:14b` for repairs.
- **Readable UI everywhere**: `.streamlit/config.toml` forces the dark theme so labels, toggles and dropdowns stay legible even if your browser or OS is in light mode. Run `streamlit run app.py` from this folder so it is picked up.
- **Whole-assignment publishing**: GitHub Publishing page, "Publish the whole assignment". Only solutions whose tests passed on their current code are included, all in one commit.

## Requirements

- Python 3.10 or newer (Python 3.12 recommended).
- Ollama installed and running locally.
- The configured Ollama model downloaded locally (default: `qwen2.5-coder:3b`).
- Docker Desktop installed and running for code testing.
- A GitHub repository and fine-grained token only if you want to publish solutions.

## Setup on macOS

1. Open this folder in VS Code.
2. Create a virtual environment:
   ```bash
   python3 -m venv .venv
   ```
3. Activate it:
   ```bash
   source .venv/bin/activate
   ```
4. Install dependencies:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Copy `.env.example` to `.env` and adjust the Ollama model or GitHub settings if needed. The default Ollama URL and model work with a standard local Ollama setup.
6. Start Ollama and ensure the model is available:
   ```bash
   ollama pull qwen2.5-coder:3b
   ```
7. Start Docker Desktop if you want to run code tests.
8. Launch the app:
   ```bash
   streamlit run app.py
   ```

## GitHub publishing setup

1. Create a GitHub repository.
2. Create a fine-grained personal access token with Contents read/write permission for that repository.
3. Set `GITHUB_TOKEN`, `GITHUB_REPO` (`owner/repository`), and optionally `GITHUB_BRANCH` in your local `.env` file.
4. Restart Streamlit.

Publishing is enabled only when the current solution has passed all tests, the tested code hash matches the code being uploaded, and the user checks the explicit approval box.

## Security notes

- Never share or commit `.env`.
- The project ZIP intentionally excludes `.env`, virtual environments, Python caches, and local credentials. Create your own `.env` from `.env.example`.
- Docker restrictions reduce risk but are not a perfect sandbox for arbitrary untrusted code. Do not expose this starter application publicly without stronger isolation, authentication, quotas, monitoring, and abuse controls.
- Review AI-generated code and test cases. Passing a small test suite does not prove correctness.
