"""
Extracts tables from PDF pages using PyMuPDF's built-in table-finding,
converting each detected table into markdown format so its structure
(rows/columns) is preserved for embedding and retrieval, rather than
being flattened into unstructured text.
"""
import fitz


def extract_tables(pdf_path: str) -> list:
    """
    Returns a list of {page_num, table_index, markdown} for every
    table detected across the document.
    """
    doc = fitz.open(pdf_path)
    all_tables = []

    for page_num, page in enumerate(doc):
        try:
            tables = page.find_tables()
            for i, table in enumerate(tables.tables):
                markdown = _table_to_markdown(table.extract())
                all_tables.append({
                    "page_num": page_num,
                    "table_index": i,
                    "markdown": markdown,
                })
        except Exception as e:
            print(f"[INFO] Table detection failed on page {page_num}: {e}")

    doc.close()
    return all_tables


def _table_to_markdown(rows: list) -> str:
    """Converts a list-of-lists table into a markdown table string."""
    if not rows:
        return ""

    cleaned_rows = [[str(cell) if cell is not None else "" for cell in row] for row in rows]

    header = cleaned_rows[0]
    separator = ["---"] * len(header)
    body = cleaned_rows[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in body:
        # Pad rows that are shorter than the header to avoid malformed markdown
        padded_row = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded_row[:len(header)]) + " |")

    return "\n".join(lines)
