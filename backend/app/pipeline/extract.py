from pathlib import Path


def extract_pdf(path: str | Path) -> tuple[str, int]:
    """Return (text, page_count)."""
    import fitz

    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    doc = fitz.open(pdf_path)
    try:
        parts = [page.get_text("text") for page in doc]
        page_count = doc.page_count
    finally:
        doc.close()
    return "\n".join(parts).strip(), page_count


def is_sparse(text: str, page_count: int, min_chars_per_page: int = 200) -> bool:
    if page_count <= 0:
        return True
    return len(text.strip()) / page_count < min_chars_per_page
