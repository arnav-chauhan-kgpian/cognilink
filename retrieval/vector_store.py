"""
vector_store.py — Persistent Vector Store using ChromaDB.
Uses sentence-transformers (all-MiniLM-L6-v2) for embeddings implicitly via Chroma,
or custom embeddings if configured.
"""

from __future__ import annotations
import math
import os
from typing import List, Dict, Optional
import chromadb
from chromadb.utils import embedding_functions

class CustomOpenAIEmbeddingFunction(chromadb.EmbeddingFunction):
    def __init__(self, openai_client, embedding_model):
        self.openai_client = openai_client
        self.embedding_model = embedding_model

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        if not input:
            return []
        try:
            resp = self.openai_client.embeddings.create(
                model=self.embedding_model, input=input
            )
            return [item.embedding for item in resp.data]
        except Exception as e:
            print(f"[VectorStore] OpenAI embedding failed: {e}. Falling back to hash.")
            return [self._simple_embed(t) for t in input]

    def name(self) -> str:
        return f"custom_{self.embedding_model}"

    @staticmethod
    def _simple_embed(text: str, dim: int = 512) -> List[float]:
        """Deterministic hash-based BoW embedding — used only as last resort."""
        import hashlib
        import math
        vec = [0.0] * dim
        for w in text.lower().split():
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            vec[h % dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


class VectorStore:
    def __init__(
        self,
        openai_client=None,
        collection_name: str = "graphrag_academic",
        embedding_model: str = "text-embedding-ada-002",
        persist_dir: str = "./data/chroma_db",
    ):
        self.openai_client   = openai_client
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.persist_dir     = persist_dir

        if not os.path.exists(self.persist_dir):
            os.makedirs(self.persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(path=self.persist_dir)

        if self.openai_client:
            self.emb_fn = CustomOpenAIEmbeddingFunction(
                openai_client=self.openai_client,
                embedding_model=self.embedding_model
            )
        else:
            self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.emb_fn,
            metadata={"hnsw:space": "cosine"}
        )

    # Indexing
    def add_chunks(self, chunks) -> None:
        if not chunks:
            return
        texts, uris, metas = [], [], []
        for c in chunks:
            if hasattr(c, "uri"):
                uri, text = c.uri, c.text
                meta = {
                    "doc_id":      c.doc_id,
                    "doc_title":   c.doc_title,
                    "chapter":     c.chapter,
                    "section":     c.section or "",
                    "chunk_index": c.chunk_index,
                }
            else:
                uri  = c["uri"]
                text = c["text"]
                meta = {k: v for k, v in c.items()
                        if k not in ("uri", "text")
                        and isinstance(v, (str, int, float))}
            
            # Chroma filters metadata for None values. Ensure no Nones.
            meta = {k: ("" if v is None else v) for k, v in meta.items()}

            texts.append(text)
            uris.append(uri)
            metas.append(meta)

        if not texts:
            return

        self.collection.upsert(
            ids=uris,
            documents=texts,
            metadatas=metas
        )
        print(f"[VectorStore:{self.collection_name}] Upserted {len(texts)} chunks "
              f"(total: {self.count()}).")

    # Retrieval
    def search(self, query: str, k: int = 10) -> List[dict]:
        results = self.collection.query(
            query_texts=[query],
            n_results=k
        )

        out = []
        if not results["ids"] or not results["ids"][0]:
            return out

        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for i in range(len(ids)):
            # Chroma with cosine space returns distance. Similarity = 1 - distance
            score = 1.0 - distances[i]
            item = {
                "uri":   ids[i],
                "text":  docs[i],
                "score": float(score),
                **metas[i],
            }
            out.append(item)

        return out

    def count(self) -> int:
        return self.collection.count()

    # Helpers
    def _custom_openai_embedding_function(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        try:
            resp = self.openai_client.embeddings.create(
                model=self.embedding_model, input=texts
            )
            return [item.embedding for item in resp.data]
        except Exception as e:
            print(f"[VectorStore] OpenAI embedding failed: {e}. Falling back to hash.")
            return [self._simple_embed(t) for t in texts]

    @staticmethod
    def _simple_embed(text: str, dim: int = 512) -> List[float]:
        """Deterministic hash-based BoW embedding — used only as last resort."""
        import hashlib
        vec = [0.0] * dim
        for w in text.lower().split():
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            vec[h % dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]