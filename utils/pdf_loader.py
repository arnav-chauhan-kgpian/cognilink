"""
pdf_loader.py — Load real PDF documents into the GraphRAG pipeline using unstructured.
Transitions from basic text extraction to robust semantic element parsing.
"""

from __future__ import annotations
import os
import re
from typing import List, Dict, Optional
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Title, NarrativeText, Text, ListItem

def load_pdf(filepath: str) -> str:
    """
    Extract text from a PDF file using `unstructured`.
    It detects titles/headings and converts them to markdown-style headings
    to preserve the structure required by the DocumentChunker.
    """
    try:
        elements = partition_pdf(
            filename=filepath,
            strategy="fast",           # Use "hi_res" if you have layout models
            infer_table_structure=False
        )
    except Exception as e:
        raise RuntimeError(f"Unstructured failed to partition PDF: {e}")

    lines = []
    for element in elements:
        text = element.text.strip()
        if not text:
            continue
            
        if isinstance(element, Title):
            # We treat upper-level titles as chapters (H1 => # Title)
            lines.append(f"\n# {text}")
        elif isinstance(element, ListItem):
            lines.append(f"- {text}")
        elif isinstance(element, NarrativeText) or isinstance(element, Text):
            lines.append(text)
            
    return "\n\n".join(lines)


def load_pdf_as_doc(
    filepath: str,
    doc_id: Optional[str] = None,
    metadata: Optional[dict] = None,
) -> dict:
    """
    Load a PDF and return a dict ready to pass to pipeline.index_documents().
    """
    filename = os.path.basename(filepath)
    title    = os.path.splitext(filename)[0].replace("_", " ").replace("-", " ")
    doc_id   = doc_id or re.sub(r'\W+', '_', title.lower())

    print(f"[PDFLoader] Loading '{filename}' via unstructured...")
    text = load_pdf(filepath)
    print(f"[PDFLoader] Extracted {len(text):,} characters from '{filename}'.")

    return {
        "doc_id":    doc_id,
        "doc_title": title,
        "text":      text,
        "metadata":  metadata or {},
    }


def load_pdf_folder(
    folder_path: str,
    metadata_map: Optional[Dict[str, dict]] = None,
) -> List[dict]:
    """
    Load all PDFs from a folder sequentially. For large folders, 
    use the asynchronous Huey celery tasks instead.
    """
    metadata_map = metadata_map or {}
    docs = []

    pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"[PDFLoader] No PDF files found in '{folder_path}'")
        return []

    print(f"[PDFLoader] Found {len(pdf_files)} PDF(s) in '{folder_path}'")
    for filename in sorted(pdf_files):
        filepath = os.path.join(folder_path, filename)
        meta     = metadata_map.get(filename, {})
        try:
            doc = load_pdf_as_doc(filepath, metadata=meta)
            docs.append(doc)
        except Exception as e:
            print(f"[PDFLoader] Failed to load '{filename}': {e}")

    return docs