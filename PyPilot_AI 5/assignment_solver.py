import solution_cache
from ai_solver import JSON_ESCAPE_NOTE, fast_mode, generate_validated

_SYSTEM = """
You are PyPilot AI, a careful Python programming assistant.
Return only one valid JSON object with exactly these keys: "title", "explanation", "code", "tests".
"""+JSON_ESCAPE_NOTE


def solve_assignment_question(question: str, on_token=None) -> dict:
    """Generate one independent Python solution for one assignment question."""
    if not question or not question.strip():
        raise ValueError("The assignment question is empty.")

    cached = solution_cache.get(question)
    if cached:
        return cached

    explain = "a ONE-sentence explanation" if fast_mode() else "a beginner-friendly explanation"
    tests = "2 to 3" if fast_mode() else "2 to 5"
    prompt = f"""
Solve ONLY the single programming question below.

Return one valid JSON object with exactly these keys:
- title: a short title
- explanation: {explain}
- code: a complete runnable Python 3 program
- tests: a list of {tests} test objects, each with "input" and "expected_output" strings

Rules:
- Solve only this question. Do not solve other questions.
- Use standard-library Python unless the question requires otherwise.
- Read input from standard input when appropriate.
- Do not include Markdown code fences around the code.
- Expected output must match the program's standard output, ignoring
  leading and trailing whitespace.
- Include ordinary and boundary test cases where appropriate.

QUESTION:
{question}
"""
    return generate_validated(prompt, _SYSTEM, max_tests=5, on_token=on_token)
