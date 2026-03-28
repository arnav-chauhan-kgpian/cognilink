"""
ikg.py  —  Information Knowledge Graph (Keyword Layer Persistent via Kùzu)

Implements the IKG as described in the paper, using Kúzu.
Structure:
    ChunkNode ──HAS_KEYWORD──► Keyword ◄──HAS_KEYWORD── ChunkNode
"""

from __future__ import annotations
import kuzu
from typing import List, Dict, Set, Optional
from utils.chunker import Chunk

class InformationKnowledgeGraph:
    def __init__(self, db_path: str = "./data/kuzu_db", db: Optional[kuzu.Database] = None):
        if db:
            self.db = db
        else:
            self.db = kuzu.Database(db_path)
        self.conn = kuzu.Connection(self.db)
        self._init_schema()

    def _init_schema(self):
        tables = [
            "CREATE NODE TABLE Keyword (kw STRING, PRIMARY KEY (kw))",
            "CREATE REL TABLE HAS_KEYWORD (FROM ChunkNode TO Keyword)"
        ]
        for query in tables:
            try:
                self.conn.execute(query)
            except RuntimeError:
                pass

    def add_chunk(self, chunk: Chunk, keywords: List[str]) -> None:
        """Register a chunk's keywords in the IKG."""
        for kw in keywords:
            kw_norm = kw.lower().strip()
            if not kw_norm:
                continue
            self.conn.execute(
                "MERGE (k:Keyword {kw: $kw})",
                {"kw": kw_norm}
            )
            self.conn.execute(
                "MATCH (c:ChunkNode {uri: $uri}), (k:Keyword {kw: $kw}) "
                "MERGE (c)-[:HAS_KEYWORD]->(k)",
                {"uri": chunk.uri, "kw": kw_norm}
            )

    def build_from_chunks(
        self,
        chunks: List[Chunk],
        extractor = None,
        num_keywords: int = 5,
    ) -> None:
        if extractor is None:
            # Inline import to avoid circular dependencies if any
            from utils.keyword_extractor import YAKEExtractor
            extractor = YAKEExtractor(num_keywords=num_keywords)

        for chunk in chunks:
            keywords = extractor.extract(chunk.text, n=num_keywords)
            chunk.keywords = keywords        
            self.add_chunk(chunk, keywords)

        print(f"[IKG] Extracted and linked keywords for {len(chunks)} chunks.")

    def get_keywords_for_chunk(self, uri: str) -> List[str]:
        res = self.conn.execute(
            "MATCH (c:ChunkNode {uri: $uri})-[:HAS_KEYWORD]->(k:Keyword) RETURN k.kw",
            {"uri": uri}
        )
        out = []
        while res.has_next():
            out.append(res.get_next()[0])
        return out

    def get_chunks_by_keyword(self, keyword: str) -> List[dict]:
        res = self.conn.execute(
            "MATCH (c:ChunkNode)-[:HAS_KEYWORD]->(k:Keyword {kw: $kw}) RETURN c",
            {"kw": keyword.lower().strip()}
        )
        return self._nodes_to_dicts(res)

    def get_related_chunks(self, uri: str) -> List[dict]:
        """
        IKS — Informed Keyword Search:
        All chunks sharing any keyword with uri
        """
        res = self.conn.execute(
            """
            MATCH (c:ChunkNode {uri: $uri})-[:HAS_KEYWORD]->(k:Keyword)<-[:HAS_KEYWORD]-(other:ChunkNode)
            WHERE other.uri <> $uri
            RETURN DISTINCT other
            """,
            {"uri": uri}
        )
        return self._nodes_to_dicts(res)

    def get_chunks_by_query_keywords(
        self,
        query_keywords: List[str],
        exclude_uris: Optional[Set[str]] = None,
    ) -> List[dict]:
        """UKS — Uninformed Keyword Search"""
        if not query_keywords:
            return []
            
        exclude_uris = exclude_uris or set()
        out_dict = {}
        
        for kw in query_keywords:
            kw_norm = kw.lower().strip()
            # Partial substring match for robustness
            res = self.conn.execute(
                """
                MATCH (k:Keyword)<-[:HAS_KEYWORD]-(c:ChunkNode)
                WHERE k.kw CONTAINS $kw
                RETURN DISTINCT c
                """,
                {"kw": kw_norm}
            )
            for node in self._nodes_to_dicts(res):
                if node['uri'] not in exclude_uris:
                    out_dict[node['uri']] = node

        return list(out_dict.values())

    def get_stats(self) -> dict:
        try:
            kws = self.conn.execute("MATCH (k:Keyword) RETURN count(k)").get_next()[0]
            edges = self.conn.execute("MATCH ()-[h:HAS_KEYWORD]->() RETURN count(h)").get_next()[0]
            chunks_with_kw = self.conn.execute("MATCH (c:ChunkNode)-[:HAS_KEYWORD]->() RETURN count(DISTINCT c)").get_next()[0]
            avg = (edges / chunks_with_kw) if chunks_with_kw > 0 else 0.0
            return {
                "unique_keywords": kws,
                "keyword_links": edges,
                "avg_keywords_per_chunk": avg
            }
        except Exception:
            return {"unique_keywords": 0, "keyword_links": 0, "avg_keywords_per_chunk": 0.0}

    def _nodes_to_dicts(self, query_result) -> List[dict]:
        out = []
        while query_result.has_next():
            row = query_result.get_next()
            node = row[0]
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
