
from pathlib import Path
from io import BytesIO

from pypdf import PdfReader


MAX_PDF_SIZE_MB = 20
MAX_PDF_PAGES = 100
MIN_TEXT_LENGTH = 30


def extract_pdf_text(pdf_bytes: bytes) -> dict:
    """Extract readable text from an uploaded PDF."""

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    max_bytes = MAX_PDF_SIZE_MB * 1024 * 1024

    if len(pdf_bytes) > max_bytes:
        raise ValueError(
            f"PDF is too large. Maximum allowed size is "
            f"{MAX_PDF_SIZE_MB} MB."
        )

    try:
        reader = PdfReader(BytesIO(pdf_bytes), strict=False)

        if reader.is_encrypted:
            raise ValueError(
                "This PDF is password-protected. "
                "Upload an unlocked PDF."
            )

        page_count = len(reader.pages)

        if page_count == 0:
            raise ValueError("The PDF contains no pages.")

        if page_count > MAX_PDF_PAGES:
            raise ValueError(
                f"The PDF contains {page_count} pages. "
                f"Maximum allowed is {MAX_PDF_PAGES} pages."
            )

        extracted_pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                raise ValueError(
                    f"Could not extract text from page {page_number}."
                ) from exc

            extracted_pages.append(
                f"--- Page {page_number} ---\n{text.strip()}"
            )

        full_text = "\n\n".join(extracted_pages).strip()

        if len(full_text) < MIN_TEXT_LENGTH:
            raise ValueError(
                "Very little readable text was found. "
                "This may be a scanned PDF. OCR support can be added later."
            )

        return {
            "filename": "uploaded.pdf",
            "page_count": page_count,
            "character_count": len(full_text),
            "text": full_text,
        }

    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            "The PDF could not be read. Make sure it is a valid PDF file."
        ) from exc
