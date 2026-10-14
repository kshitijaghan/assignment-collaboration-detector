"""
document_parser.py

Extracts text from TXT, PDF, and DOCX files.
Handles raw file paths, file-like objects (BytesIO), and Streamlit UploadedFile objects.
Gracefully detects empty documents, unsupported extensions, and scanned/unreadable PDFs.
"""

import io
import os
from typing import Optional, Union


class DocumentParsingError(Exception):
    """Custom exception raised when a document cannot be parsed or contains no extractable text."""
    pass


def _get_filename_and_bytes(file_source: Union[str, bytes, io.BytesIO, object], filename: Optional[str] = None):
    """
    Extracts raw bytes and resolves the filename/extension from various file input types.
    """
    detected_name = filename or ""

    # Streamlit UploadedFile has .name and .getvalue() or .read()
    if hasattr(file_source, "name") and not detected_name:
        detected_name = getattr(file_source, "name")

    if isinstance(file_source, (str, os.PathLike)):
        filepath = str(file_source)
        if not detected_name:
            detected_name = os.path.basename(filepath)
        if not os.path.exists(filepath):
            raise DocumentParsingError(f"File not found: {filepath}")
        with open(filepath, "rb") as f:
            raw_bytes = f.read()
    elif isinstance(file_source, bytes):
        raw_bytes = file_source
    elif hasattr(file_source, "getvalue"):
        raw_bytes = file_source.getvalue()
    elif hasattr(file_source, "read"):
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        raw_bytes = file_source.read()
        if hasattr(file_source, "seek"):
            file_source.seek(0)
    else:
        raise DocumentParsingError(f"Unsupported file source type: {type(file_source).__name__}")

    if not raw_bytes or len(raw_bytes.strip()) == 0:
        raise DocumentParsingError(f"The file '{detected_name or 'uploaded document'}' is empty (0 bytes).")

    return detected_name, raw_bytes


def extract_from_txt(raw_bytes: bytes, filename: str = "") -> str:
    """
    Extracts text from plain text bytes with fallback encoding detection.
    """
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    for enc in encodings:
        try:
            text = raw_bytes.decode(enc)
            cleaned = text.strip()
            if not cleaned:
                raise DocumentParsingError(f"The text file '{filename}' contains no readable text.")
            return cleaned
        except UnicodeDecodeError:
            continue
    raise DocumentParsingError(f"Could not decode text file '{filename}' using standard text encodings.")


def extract_from_pdf(raw_bytes: bytes, filename: str = "") -> str:
    """
    Extracts text from PDF bytes using PyMuPDF.
    Raises informative error for scanned/image-only PDFs with no extractable text.
    """
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf
        except ImportError:
            raise DocumentParsingError("PyMuPDF (pymupdf) is required for PDF extraction but is not installed.")

    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception as e:
        raise DocumentParsingError(f"Failed to open PDF document '{filename}': {str(e)}")

    if len(doc) == 0:
        doc.close()
        raise DocumentParsingError(f"The PDF file '{filename}' contains 0 pages.")

    extracted_pages = []
    for page_idx in range(len(doc)):
        try:
            page = doc[page_idx]
            page_text = page.get_text("text")
            if page_text:
                extracted_pages.append(page_text.strip())
        except Exception:
            continue

    doc.close()
    full_text = "\n\n".join(extracted_pages).strip()

    if not full_text:
        raise DocumentParsingError(
            f"The PDF file '{filename}' contains no extractable digital text. "
            "Scanned image-only PDFs or protected documents without a text layer are currently not supported."
        )

    return full_text


def extract_from_docx(raw_bytes: bytes, filename: str = "") -> str:
    """
    Extracts text from Word .docx bytes using python-docx.
    Extracts paragraphs and table contents.
    """
    try:
        from docx import Document
    except ImportError:
        raise DocumentParsingError("python-docx is required for DOCX extraction but is not installed.")

    try:
        doc_stream = io.BytesIO(raw_bytes)
        doc = Document(doc_stream)
    except Exception as e:
        raise DocumentParsingError(f"Failed to open Word document '{filename}': {str(e)}")

    text_parts = []
    for p in doc.paragraphs:
        p_text = p.text.strip()
        if p_text:
            text_parts.append(p_text)

    # Also extract text from tables
    for table in doc.tables:
        for row in table.rows:
            row_texts = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_texts:
                text_parts.append(" | ".join(row_texts))

    full_text = "\n\n".join(text_parts).strip()
    if not full_text:
        raise DocumentParsingError(f"The Word document '{filename}' contains no readable text content.")

    return full_text


def extract_text(file_source: Union[str, bytes, io.BytesIO, object], filename: Optional[str] = None) -> str:
    """
    Unified entry point to extract text from TXT, PDF, or DOCX sources.

    Parameters:
        file_source: File path, bytes, or file-like object (e.g. Streamlit UploadedFile).
        filename: Optional filename hint to determine extension.

    Returns:
        Extracted raw string content.

    Raises:
        DocumentParsingError: On unsupported extensions, empty files, or extraction failures.
    """
    resolved_name, raw_bytes = _get_filename_and_bytes(file_source, filename)

    lower_name = resolved_name.lower()
    if lower_name.endswith(".txt"):
        return extract_from_txt(raw_bytes, resolved_name)
    elif lower_name.endswith(".pdf"):
        return extract_from_pdf(raw_bytes, resolved_name)
    elif lower_name.endswith(".docx"):
        return extract_from_docx(raw_bytes, resolved_name)
    elif lower_name.endswith(".doc"):
        raise DocumentParsingError(
            f"Legacy Word format '.doc' is not supported. Please save '{resolved_name}' as a modern '.docx' file or '.txt' and re-upload."
        )
    else:
        ext = os.path.splitext(resolved_name)[1] if resolved_name else "unknown"
        raise DocumentParsingError(
            f"Unsupported file format '{ext}' for '{resolved_name or 'uploaded file'}'. "
            "Supported formats are: TXT (.txt), PDF (.pdf), and Word (.docx)."
        )
