"""
dkg.py  —  Document Knowledge Graph (Persistent via Kùzu)

Builds a tree-structured graph that mirrors each document's hierarchy using Kùzu DB.
"""

from __future__ import annotations
import kuzu
from typing import List, Dict, Optional
from utils.chunker import Chunk

class DocumentKnowledgeGraph:
    def __init__(self, db_path: str = "./data/kuzu_db", db: Optional[kuzu.Database] = None):
        if db:
            self.db = db
        else:
            self.db = kuzu.Database(db_path)
        self.conn = kuzu.Connection(self.db)
        self._init_schema()

    def _init_schema(self):
        # We catch exceptions if tables already exist.
        tables = [
            "CREATE NODE TABLE Document (doc_id STRING, title STRING, PRIMARY KEY (doc_id))",
            "CREATE NODE TABLE Chapter (chap_id STRING, doc_id STRING, title STRING, PRIMARY KEY (chap_id))",
            "CREATE NODE TABLE Section (sec_id STRING, doc_id STRING, title STRING, PRIMARY KEY (sec_id))",
            "CREATE NODE TABLE ChunkNode (uri STRING, text STRING, doc_id STRING, doc_title STRING, chapter STRING, section STRING, chunk_index INT64, token_count INT64, PRIMARY KEY (uri))",
            "CREATE REL TABLE HAS_CHAPTER (FROM Document TO Chapter)",
            "CREATE REL TABLE HAS_SECTION (FROM Chapter TO Section)",
            "CREATE REL TABLE HAS_CHUNK_CHAP (FROM Chapter TO ChunkNode)",
            "CREATE REL TABLE HAS_CHUNK_SEC (FROM Section TO ChunkNode)",
            "CREATE REL TABLE NEXT_CHUNK (FROM ChunkNode TO ChunkNode)"
        ]
        for query in tables:
            try:
                self.conn.execute(query)
            except RuntimeError as e:
                pass  # Ignore already exists errors

    def add_document(
        self,
        doc_id: str,
        doc_title: str,
        chunks: List[Chunk],
        metadata: Optional[dict] = None,
    ) -> None:
        """Add a full document's chunk list to the Kùzu DKG."""
        
        self.conn.execute(
            "MERGE (d:Document {doc_id: $doc_id}) ON MATCH SET d.title = $title ON CREATE SET d.title = $title",
            parameters={"doc_id": doc_id, "title": doc_title}
        )

        chap_keys, sec_keys = set(), set()
        prev_uri = None

        for chunk in chunks:
            # Chapter
            chap_key = f"{doc_id}::{chunk.chapter}"
            if chap_key not in chap_keys:
                self.conn.execute(
                    "MERGE (c:Chapter {chap_id: $chap_id}) ON CREATE SET c.doc_id=$doc_id, c.title=$title",
                    parameters={"chap_id": chap_key, "doc_id": doc_id, "title": chunk.chapter}
                )
                self.conn.execute(
                    "MATCH (d:Document {doc_id: $doc_id}), (c:Chapter {chap_id: $chap_id}) "
                    "MERGE (d)-[:HAS_CHAPTER]->(c)",
                    parameters={"doc_id": doc_id, "chap_id": chap_key}
                )
                chap_keys.add(chap_key)

            # Section
            if chunk.section:
                sec_key = f"{doc_id}::{chunk.chapter}::{chunk.section}"
                if sec_key not in sec_keys:
                    self.conn.execute(
                        "MERGE (s:Section {sec_id: $sec_id}) ON CREATE SET s.doc_id=$doc_id, s.title=$title",
                        parameters={"sec_id": sec_key, "doc_id": doc_id, "title": chunk.section}
                    )
                    self.conn.execute(
                        "MATCH (c:Chapter {chap_id: $chap_id}), (s:Section {sec_id: $sec_id}) "
                        "MERGE (c)-[:HAS_SECTION]->(s)",
                        parameters={"chap_id": chap_key, "sec_id": sec_key}
                    )
                    sec_keys.add(sec_key)

            # ChunkNode
            self.conn.execute(
                "MERGE (ch:ChunkNode {uri: $uri}) "
                "ON CREATE SET ch.text=$text, ch.doc_id=$doc_id, ch.doc_title=$doc_title, ch.chapter=$chapter, ch.section=$section, ch.chunk_index=$chunk_index, ch.token_count=$token_count",
                parameters={
                    "uri": chunk.uri, "text": chunk.text, 
                    "doc_id": doc_id, "doc_title": doc_title,
                    "chapter": chunk.chapter, "section": chunk.section or "", 
                    "chunk_index": chunk.chunk_index, "token_count": chunk.token_count or 0
                }
            )

            # Edge to parent
            if chunk.section:
                self.conn.execute(
                    "MATCH (s:Section {sec_id: $sec_id}), (ch:ChunkNode {uri: $uri}) MERGE (s)-[:HAS_CHUNK_SEC]->(ch)",
                    parameters={"sec_id": sec_key, "uri": chunk.uri}
                )
            else:
                self.conn.execute(
                    "MATCH (c:Chapter {chap_id: $chap_id}), (ch:ChunkNode {uri: $uri}) MERGE (c)-[:HAS_CHUNK_CHAP]->(ch)",
                    parameters={"chap_id": chap_key, "uri": chunk.uri}
                )

            # Sequential constraint
            if prev_uri:
                self.conn.execute(
                    "MATCH (p:ChunkNode {uri: $prev}), (c:ChunkNode {uri: $curr}) MERGE (p)-[:NEXT_CHUNK]->(c)",
                    parameters={"prev": prev_uri, "curr": chunk.uri}
                )
            prev_uri = chunk.uri

        print(f"[DKG] Indexed '{doc_title}': {len(chunks)} chunks.")

    def get_chapter_chunks(self, uri: str) -> List[dict]:
        """ICS — direct sibling matching via properties for robustness."""
        res = self.conn.execute(
            "MATCH (c1:ChunkNode {uri: $uri}), (c2:ChunkNode {doc_id: c1.doc_id, chapter: c1.chapter}) RETURN c2",
            {"uri": uri}
        )
        return self._nodes_to_dicts(res)

    def get_chunk_by_uri(self, uri: str) -> Optional[dict]:
        res = self.conn.execute("MATCH (c:ChunkNode {uri: $uri}) RETURN c", {"uri": uri})
        out = self._nodes_to_dicts(res)
        return out[0] if out else None

    def get_all_chunks(self) -> List[dict]:
        res = self.conn.execute("MATCH (c:ChunkNode) RETURN c")
        return self._nodes_to_dicts(res)

    def get_stats(self) -> dict:
        try:
            chunks = self.conn.execute("MATCH (c:ChunkNode) RETURN count(c)").get_next()[0]
            chapters = self.conn.execute("MATCH (c:Chapter) RETURN count(c)").get_next()[0]
            sections = self.conn.execute("MATCH (s:Section) RETURN count(s)").get_next()[0]
            docs = self.conn.execute("MATCH (d:Document) RETURN count(d)").get_next()[0]
            
            e1 = self.conn.execute("MATCH ()-[r:HAS_CHAPTER]->() RETURN count(r)").get_next()[0]
            e2 = self.conn.execute("MATCH ()-[r:HAS_SECTION]->() RETURN count(r)").get_next()[0]
            e3 = self.conn.execute("MATCH ()-[r:HAS_CHUNK_CHAP]->() RETURN count(r)").get_next()[0]
            e4 = self.conn.execute("MATCH ()-[r:HAS_CHUNK_SEC]->() RETURN count(r)").get_next()[0]
            e5 = self.conn.execute("MATCH ()-[r:NEXT_CHUNK]->() RETURN count(r)").get_next()[0]
            total_edges = e1 + e2 + e3 + e4 + e5
            
            return {
                "chunk": chunks,
                "chapter": chapters,
                "section": sections,
                "document": docs,
                "total_nodes": chunks + chapters + sections + docs,
                "total_edges": total_edges
            }
        except Exception:
            return {
                "chunk": 0, "chapter": 0, "section": 0, "document": 0,
                "total_nodes": 0, "total_edges": 0
            }

    def _nodes_to_dicts(self, query_result) -> List[dict]:
        out = []
        while query_result.has_next():
            row = query_result.get_next()
            node = row[0]
            # Convert Kuzu node representation to standard dict
            out.append({
                "uri": node.get("uri"),
                "text": node.get("text"),
                "doc_id": node.get("doc_id"),
                "doc_title": node.get("doc_title"),
                "chapter": node.get("chapter"),
                "section": node.get("section", ""),
                "chunk_index": node.get("chunk_index"),
            })
        return out
