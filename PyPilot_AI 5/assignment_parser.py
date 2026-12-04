import re

from ai_solver import _call_ollama, get_model, parse_json_response

CHUNK_CHARS = 5000
CHUNK_OVERLAP = 500
MAX_QUESTIONS = 50

_PROMPT = """
Read this part of a programming assignment and identify every distinct question
that requires a separate answer or program.

Return ONLY a valid JSON object in this exact format:
{{
  "questions": ["Question 1 text", "Question 2 text"]
}}

Rules:
- Preserve the original question numbering when available.
- Include programming exercises and coding subquestions.
- Copy the question text faithfully; do not invent, shorten or solve questions.
- Ignore page numbers, headers, footers, and general instructions.
- The text may start or end mid-question; include only questions that are complete
  or substantially present.
- If there are no programming questions, return an empty questions list.

ASSIGNMENT TEXT:
{excerpt}
"""


def split_chunks(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split long text into overlapping chunks, preferring to break on blank lines."""
    text = text.strip()
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind("\n\n", start + size // 2, end)
            if cut != -1:
                end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def _norm(question: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()


def dedupe_questions(questions: list[str]) -> list[str]:
    """Drop repeats caused by chunk overlap (exact, or one contained in another)."""
    kept: list[str] = []
    keys: list[str] = []
    for q in questions:
        key = _norm(q)
        if not key:
            continue
        dup = False
        for i, other in enumerate(keys):
            if key == other or key in other or other in key:
                dup = True
                if len(key) > len(other):  # keep the fuller version
                    kept[i], keys[i] = q, key
                break
        if not dup:
            kept.append(q)
            keys.append(key)
    return kept


def extract_assignment_questions(pdf_text: str, progress=None) -> list[str]:
    """Identify distinct programming questions in extracted PDF text.

    Long documents are processed in overlapping chunks so nothing past the first
    few pages is silently ignored. `progress(done, total)` is called after each chunk.
    """
    if not pdf_text or not pdf_text.strip():
        raise ValueError("No PDF text is available to analyze.")

    chunks = split_chunks(pdf_text)
    found: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        raw = _call_ollama(_PROMPT.format(excerpt=chunk), model=get_model("detect"))
        result = parse_json_response(raw)
        questions = result.get("questions")
        if not isinstance(questions, list):
            raise RuntimeError("The AI returned an invalid questions list.")
        found.extend(q.strip() for q in questions if isinstance(q, str) and q.strip())
        if progress:
            progress(i, len(chunks))

    cleaned = dedupe_questions(found)
    if len(cleaned) > MAX_QUESTIONS:
        raise RuntimeError("More than 50 questions were detected. Review the PDF or split it.")
    return cleaned
