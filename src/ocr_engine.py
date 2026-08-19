"""
OCR engine for scanned/image-only PDF pages, using pytesseract (with
EasyOCR as a fallback if Tesseract isn't installed on the system --
Tesseract requires a separate system-level install, EasyOCR is pure Python).
"""
import io
from PIL import Image


def _ocr_with_tesseract(image_bytes: bytes) -> str:
    import pytesseract
    image = Image.open(io.BytesIO(image_bytes))
    return pytesseract.image_to_string(image).strip()


def _ocr_with_easyocr(image_bytes: bytes) -> str:
    import easyocr
    import numpy as np
    reader = easyocr.Reader(["en"], gpu=False)
    image = Image.open(io.BytesIO(image_bytes))
    result = reader.readtext(np.array(image), detail=0)
    return " ".join(result).strip()


def ocr_image(image_bytes: bytes) -> dict:
    """
    Runs OCR on an image, trying Tesseract first (faster, needs system
    install) and falling back to EasyOCR (slower, pure Python, no
    system dependency) if Tesseract isn't available.
    """
    try:
        text = _ocr_with_tesseract(image_bytes)
        if text:
            return {"text": text, "engine": "tesseract", "success": True}
        raise ValueError("Tesseract returned empty text")
    except Exception as e:
        print(f"[INFO] Tesseract OCR unavailable/failed ({e}); trying EasyOCR fallback.")
        try:
            text = _ocr_with_easyocr(image_bytes)
            return {"text": text, "engine": "easyocr", "success": True}
        except Exception as e2:
            print(f"[INFO] EasyOCR also failed ({e2}).")
            return {"text": "", "engine": "none", "success": False, "error": str(e2)}


def ocr_scanned_pages(scanned_pages: list) -> list:
    """Runs OCR on every scanned page, returning [{page_num, text}]."""
    results = []
    for page in scanned_pages:
        ocr_result = ocr_image(page["image_bytes"])
        results.append({"page_num": page["page_num"], "text": ocr_result["text"]})
    return results
