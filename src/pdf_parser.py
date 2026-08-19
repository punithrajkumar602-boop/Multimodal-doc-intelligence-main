"""
Parses a PDF using PyMuPDF (fitz), classifying each page as:
- "text": has enough native extractable text
- "scanned": little/no extractable text (likely an image-only page, needs OCR)
Also extracts embedded images from every page for the vision-QA path.
"""
import fitz  # PyMuPDF

from src.config import MIN_TEXT_LENGTH_FOR_NATIVE_PAGE


def parse_pdf(pdf_path: str) -> dict:
    """
    Returns a dict with:
      - text_pages: [{page_num, text}]
      - scanned_pages: [{page_num, image_bytes}]  -- needs OCR
      - page_images: [{page_num, image_index, image_bytes}] -- embedded images, for vision QA
    """
    doc = fitz.open(pdf_path)
    text_pages = []
    scanned_pages = []
    page_images = []

    for page_num, page in enumerate(doc):
        text = page.get_text().strip()

        if len(text) >= MIN_TEXT_LENGTH_FOR_NATIVE_PAGE:
            text_pages.append({"page_num": page_num, "text": text})
        else:
            # Likely a scanned/image-only page -- render it to an image for OCR
            pix = page.get_pixmap(dpi=200)
            scanned_pages.append({"page_num": page_num, "image_bytes": pix.tobytes("png")})

        # Also extract any embedded images (charts, figures, photos) regardless
        # of whether the page has native text, since a text page can still
        # contain a chart that needs vision understanding
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            try:
                base_image = doc.extract_image(xref)
                page_images.append({
                    "page_num": page_num,
                    "image_index": img_index,
                    "image_bytes": base_image["image"],
                    "ext": base_image["ext"],
                })
            except Exception as e:
                print(f"[INFO] Could not extract image {img_index} on page {page_num}: {e}")

    doc.close()

    return {
        "text_pages": text_pages,
        "scanned_pages": scanned_pages,
        "page_images": page_images,
        "total_pages": len(text_pages) + len(scanned_pages),
    }
