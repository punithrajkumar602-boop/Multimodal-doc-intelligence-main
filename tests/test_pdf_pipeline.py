"""
Unit tests for the PDF parsing, table extraction, and OCR fallback logic.
Uses a small PDF generated on the fly with PyMuPDF, so these tests don't
require any external sample files or a live LLM API key.
Run with: pytest tests/
"""
import sys
import os
import fitz
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pdf_parser import parse_pdf
from src.table_extractor import extract_tables, _table_to_markdown
from src.ocr_engine import ocr_image

TEST_PDF_PATH = os.path.join(os.path.dirname(__file__), "test_sample.pdf")


def _build_test_pdf():
    """Builds a small PDF with text and a real bordered table for testing."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Test Report", fontsize=18)
    page.insert_text((72, 90), "This is a test document with sample content for unit testing.", fontsize=11)

    table_data = [["Name", "Score"], ["Alice", "95"], ["Bob", "88"]]
    x0, y0 = 72, 130
    col_widths = [100, 100]
    row_height = 20
    for r, row in enumerate(table_data):
        x = x0
        for c, cell in enumerate(row):
            rect = fitz.Rect(x, y0 + r * row_height, x + col_widths[c], y0 + (r + 1) * row_height)
            page.draw_rect(rect)
            page.insert_text((x + 5, y0 + r * row_height + 14), cell, fontsize=10)
            x += col_widths[c]

    doc.save(TEST_PDF_PATH)
    doc.close()


def setup_module(module):
    _build_test_pdf()


def teardown_module(module):
    if os.path.exists(TEST_PDF_PATH):
        os.remove(TEST_PDF_PATH)


def test_parse_pdf_classifies_text_page_correctly():
    result = parse_pdf(TEST_PDF_PATH)
    assert result["total_pages"] == 1
    assert len(result["text_pages"]) == 1
    assert len(result["scanned_pages"]) == 0
    assert "Test Report" in result["text_pages"][0]["text"]


def test_extract_tables_finds_real_bordered_table():
    tables = extract_tables(TEST_PDF_PATH)
    assert len(tables) == 1
    assert "Alice" in tables[0]["markdown"]
    assert "Score" in tables[0]["markdown"]


def test_table_to_markdown_produces_valid_structure():
    rows = [["A", "B"], ["1", "2"]]
    markdown = _table_to_markdown(rows)
    assert "| A | B |" in markdown
    assert "| --- | --- |" in markdown
    assert "| 1 | 2 |" in markdown


def test_table_to_markdown_handles_empty_input():
    assert _table_to_markdown([]) == ""


def test_table_to_markdown_pads_short_rows():
    rows = [["A", "B", "C"], ["1"]]  # second row shorter than header
    markdown = _table_to_markdown(rows)
    lines = markdown.split("\n")
    assert len(lines) == 3
    # every line should have the same number of pipe-separated cells as the header
    assert lines[2].count("|") == lines[0].count("|")


def test_ocr_image_handles_invalid_input_gracefully():
    result = ocr_image(b"not a real image")
    assert result["success"] is False
    assert "error" in result


def test_parse_pdf_raises_no_error_on_valid_file():
    # Should not raise, and should report reasonable totals
    result = parse_pdf(TEST_PDF_PATH)
    assert result["total_pages"] > 0
