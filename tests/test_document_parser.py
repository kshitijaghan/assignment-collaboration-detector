"""
test_document_parser.py

Tests document parsing across TXT, PDF, and DOCX files.
Verifies graceful handling of empty documents, scanned PDFs, and unsupported extensions.
"""

import os
import pytest
from src.document_parser import (
    DocumentParsingError,
    extract_from_docx,
    extract_from_pdf,
    extract_from_txt,
    extract_text,
)

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_docs")


def test_extract_txt_valid():
    path = os.path.join(SAMPLE_DIR, "sample_a.txt")
    text = extract_text(path)
    assert "Breadth-First Search" in text
    assert "O(V + E)" in text


def test_extract_pdf_valid():
    path = os.path.join(SAMPLE_DIR, "sample_doc.pdf")
    text = extract_text(path)
    assert "QuickSort partitions an array" in text
    assert "O(n log n)" in text


def test_extract_docx_valid():
    path = os.path.join(SAMPLE_DIR, "sample_doc.docx")
    text = extract_text(path)
    assert "Object-Oriented Programming" in text
    assert "encapsulation" in text
    assert "Metric | Score" in text


def test_extract_empty_txt_raises_error():
    path = os.path.join(SAMPLE_DIR, "empty_doc.txt")
    with pytest.raises(DocumentParsingError) as exc_info:
        extract_text(path)
    assert "empty" in str(exc_info.value).lower()


def test_extract_scanned_or_empty_pdf_raises_error():
    path = os.path.join(SAMPLE_DIR, "empty_scanned.pdf")
    with pytest.raises(DocumentParsingError) as exc_info:
        extract_text(path)
    assert "no extractable digital text" in str(exc_info.value).lower()


def test_unsupported_file_extension():
    with pytest.raises(DocumentParsingError) as exc_info:
        extract_text(b"some binary content", filename="assignment.zip")
    assert "unsupported file format" in str(exc_info.value).lower()


def test_missing_file_raises_error():
    with pytest.raises(DocumentParsingError) as exc_info:
        extract_text("non_existent_file_xyz.txt")
    assert "not found" in str(exc_info.value).lower()
