# Cogni.link: High-Performance Multi-Hop Knowledge Graph RAG

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)](https://streamlit.io/)

A cognitive retrieval engine built on persistent knowledge graphs for advanced logical inference and multi-hop reasoning at scale.

## 🚀 Key Features

*   **Multi-Hop Reasoning**: Traverses relationships (Document → Chapter → Section → Chunk) and semantic Keywords to answer complex queries that span multiple sources.
*   **Persistent Storage**:
    *   **Kùzu DB**: High-performance on-disk graph database for structural relationships.
    *   **ChromaDB**: Reliable vector store for semantic similarity search.
*   **Asynchronous Processing**: Integrated with **Huey** for background document ingestion, ensuring the UI remains responsive during large-scale indexing.
*   **Advanced Evaluation**: Built-in **Ragas** benchmarking pipeline to compare GraphRAG performance against Naive RAG across metrics like Faithfulness, Context Precision, and Answer Relevancy.
*   **Modern UI**: Sleek Streamlit dashboard with real-time graph visualization (powered by Vis.js), document management, and an interactive Q&A explorer.

## 🛠️ Tech Stack

*   **Logic**: Python 3.10+
*   **LLM/Embeddings**: OpenAI (GPT-4o/mini) + HuggingFace (sentence-transformers)
*   **Graph Engine**: [Kùzu](https://kuzudb.com/)
*   **Vector DB**: [ChromaDB](https://www.trychroma.com/)
*   **Task Queue**: [Huey](https://github.com/coleifer/huey)
*   **Evaluation**: [Ragas](https://github.com/explodinggradients/ragas)
*   **Frontend**: Streamlit + Vis.js

## 🏁 Quick Start

### 1. Requirements
Ensure you have Python 3.10+ installed.

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/arnav-chauhan-kgpian/cognilink.git
cd cognilink

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your_api_key_here
# Optional:
# RAGAS_EVAL_MODEL=gpt-4o-mini
# RAGAS_EVAL_HF_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

### 4. Running the Engine
You need to run two processes: the **Background Worker** (for indexing) and the **Streamlit App**.

**Terminal 1 (Worker):**
```bash
.\run_worker.bat
```

**Terminal 2 (App):**
```bash
.\run_app.bat
```

## 📈 Evaluation Benchmarks

The system includes a pre-packaged academic dataset to demonstrate its multi-hop capabilities. Navigate to the **Evaluation** tab in the UI to run a head-to-head comparison between GraphRAG and Naive RAG.

| Metric | GraphRAG | Naive RAG | Benefit |
| :--- | :--- | :--- | :--- |
| **Context Recall** | Higher | Lower | Finds info across docs |
| **Multi-Hop Accuracy** | Superior | Fails | Connects the dots |

## 🏗️ Architecture

1.  **Ingestion**: Documents are chunked and analyzed for keywords.
2.  **Structural Graph**: Nodes (Document, Chapter, Section, Chunk) and Edges (HAS_CHAPTER, NEXT_CHUNK, etc.) are stored in Kùzu.
3.  **Semantic Graph**: Chunk-Keyword relationships are indexed to enable bridging across different sections.
4.  **Retrieval**: Hybrid search combines vector similarity with graph traversal (Structural + Semantic) to build a rich context window.
5.  **Generation**: LLM synthesizes the answer using the high-precision retrieval context.

## 📄 License
This project is licensed under the Apache 2.0 License.