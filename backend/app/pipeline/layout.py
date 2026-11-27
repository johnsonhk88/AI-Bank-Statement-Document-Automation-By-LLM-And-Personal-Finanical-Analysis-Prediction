from __future__ import annotations

from pathlib import Path

from app.config import settings


def ocr_with_layout(pdf_path: str | Path) -> str:
    """YOLO DocLayNet regions + Tesseract. Returns empty string if extras are missing."""
    try:
        import fitz
        import pytesseract
        from PIL import Image
        from ultralytics import YOLO
    except ImportError:
        return ""

    weights = settings.YOLO_WEIGHTS
    if not weights:
        candidate = (
            Path(__file__).resolve().parents[3]
            / "notebooks"
            / "yolo-layout-analysis"
            / "dev"
            / "weights"
            / "yolov10n-doclaynet.pt"
        )
        weights = str(candidate) if candidate.exists() else ""
    if not weights or not Path(weights).exists():
        return _tesseract_pages(pdf_path)

    try:
        model = YOLO(weights)
    except Exception:
        return _tesseract_pages(pdf_path)

    doc = fitz.open(pdf_path)
    chunks: list[str] = []
    try:
        for page in doc:
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            try:
                results = model.predict(img, verbose=False)
            except Exception:
                chunks.append(pytesseract.image_to_string(img))
                continue
            if not results:
                chunks.append(pytesseract.image_to_string(img))
                continue
            boxes = getattr(results[0], "boxes", None)
            if boxes is None or len(boxes) == 0:
                chunks.append(pytesseract.image_to_string(img))
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            for x1, y1, x2, y2 in xyxy:
                crop = img.crop((int(x1), int(y1), int(x2), int(y2)))
                chunks.append(pytesseract.image_to_string(crop))
    finally:
        doc.close()
    return "\n".join(c.strip() for c in chunks if c and c.strip())


def _tesseract_pages(pdf_path: str | Path) -> str:
    try:
        import fitz
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    doc = fitz.open(pdf_path)
    parts = []
    try:
        for page in doc:
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            parts.append(pytesseract.image_to_string(img))
    finally:
        doc.close()
    return "\n".join(parts).strip()
