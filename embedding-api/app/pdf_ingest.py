from io import BytesIO
from typing import List, Dict, Any

from pypdf import PdfReader


def extract_pdf_text(file_bytes: bytes) -> List[Dict[str, Any]]:
    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        pages.append({"page_number": i, "text": text})
    return pages
