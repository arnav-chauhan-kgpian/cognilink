"""
tasks.py — Background tasks using Huey (SQLite backend)
"""
import os
from huey import SqliteHuey
from pipeline import GraphRAGPipeline
from utils.pdf_loader import load_pdf_as_doc

# Initialize Huey with a local SQLite database
db_path = os.path.join(os.path.dirname(__file__), "data", "huey.db")

# Ensure data directory exists
os.makedirs(os.path.dirname(db_path), exist_ok=True)

huey = SqliteHuey(filename=db_path)

# Lazy pipeline initialization to prevent loading heavy models multiple times
_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = GraphRAGPipeline()
    return _pipeline

@huey.task()
def index_document_task(filepath: str, doc_id: str = None, metadata: dict = None):
    """
    Background task to parse and index a PDF document into the Kùzu graphs 
    and Chroma vector store.
    """
    print(f"[Worker] Starting ingestion for {filepath}")
    doc = load_pdf_as_doc(filepath, doc_id, metadata)
    
    pipeline = get_pipeline()
    chunks_created = pipeline.index_document(
        text=doc["text"],
        doc_id=doc["doc_id"],
        doc_title=doc["doc_title"],
        metadata=doc.get("metadata")
    )
    print(f"[Worker] Completed ingestion for {filepath}. Created {chunks_created} chunks.")
    return chunks_created
