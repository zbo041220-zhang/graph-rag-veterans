---
name: "graph-rag-veterans"
description: "Graph RAG document Q&A system for Veterans Affairs Bureau policies. Invoke when user asks about veterans affairs policies, military benefits, disability compensation, martyrs' burial, or needs to query government documents using RAG technology."
---

# Graph RAG 退伍军人事务政策问答系统

A production-ready Graph RAG (Retrieval-Augmented Generation) system specifically designed for **Veterans Affairs Bureau (退伍军人事务管理局)** policy document management and intelligent Q&A.

## Core Capabilities

| Feature | Description |
|---------|-------------|
| **Vector Search** | FAISS + BGE-large-zh-v1.5 embeddings for semantic retrieval |
| **Knowledge Graph** | DFS-based multi-hop reasoning for complex policy relations |
| **Structured Data** | SQLite storage for tables/forms in policy documents |
| **Hybrid Retrieval** | BM25 keyword + Vector semantic search fusion |
| **Reranker** | Cross-encoder re-ranking for precision improvement |
| **Document Cleaning** | Regex-based red-header government document cleaning |
| **Structure Splitting** | Chapter/section-aware document chunking |

## Supported Document Types

- PDF (.pdf) - Policy documents, regulations
- Word (.docx) - Government orders, notices
- Excel (.xlsx, .xls) - Forms, tables, structured data
- Text (.txt) - Plain text documents

## Quick Start

### Prerequisites

```bash
# Python 3.10+
pip install -r requirements.txt

# Set API Key
export DASHSCOPE_API_KEY="your-dashscope-api-key"
```

### Initialize System

```python
from main import RAGDocumentSystem

# Create system instance
system = RAGDocumentSystem(
    api_key="your-dashscope-api-key",
    use_graph=True,           # Enable knowledge graph
    use_query_rewrite=True    # Enable query rewriting
)

# Ingest documents
system.ingest_documents(directory="./documents")

# Initialize RAG pipeline
system.initialize_rag()

# Query
result = system.query("光荣院最低要设置多少张床位？")
print(result["answer"])
# => 根据规定，每所光荣院床位数应当不低于50张...

# Get chunk IDs for evaluation
print(result.get("chunk_ids", []))
```

### Command Line Usage

```bash
# Ingest documents
python main.py --ingest ./documents

# Interactive mode
python main.py

# Single query
python main.py --query "伤残抚恤金怎么申请？"

# Disable knowledge graph
python main.py --no-graph --query "..."
```

## API Server (FastAPI)

Start the REST API server:

```bash
python api_server.py
```

Or with custom configuration:

```bash
python api_server.py --host 0.0.0.0 --port 8000 --api-key your-key
```

### API Endpoints

#### POST `/api/query`
Query the RAG system with a natural language question.

**Request:**
```json
{
  "question": "光荣院里服务对象的居住用房每间最小多少平方米？",
  "use_reranker": true,
  "use_graph": true,
  "top_k": 5
}
```

**Response:**
```json
{
  "answer": "根据《光荣院管理办法》第二十七条规定，服务对象居住用房每间应当不小于15平方米...",
  "chunk_ids": ["chunk_...光荣院管理办法.pdf_91_ff13bcbb"],
  "sources": [
    {
      "content": "服务对象居住用房每间应当不小于15平方米...",
      "score": 0.92,
      "chunk_id": "chunk_...光荣院管理办法.pdf_91_ff13bcbb"
    }
  ],
  "metadata": {
    "model": "qwen-plus",
    "retrieval_method": "hybrid",
    "latency_ms": 1234
  }
}
```

#### POST `/api/ingest`
Ingest new documents into the system.

**Request:**
```json
{
  "file_path": "./documents/new_policy.pdf",
  "build_graph": true
}
```

**Response:**
```json
{
  "success": true,
  "chunks_created": 12,
  "structured_records": 3,
  "graph_entities": 45,
  "message": "Document ingested successfully"
}
```

#### GET `/api/status`
Check system status and statistics.

**Response:**
```json
{
  "status": "ready",
  "vector_db_loaded": true,
  "total_chunks": 53,
  "knowledge_graph_entities": 128,
  "supported_formats": ["pdf", "docx", "xlsx", "txt"]
}
```

#### POST `/api/eval`
Run A/B evaluation (with/without reranker).

**Request:**
```json
{
  "dataset_path": "./evaluation/golden_dataset.xlsx",
  "metrics": ["faithfulness", "hit_rate", "mmr", "chunk_rank"]
}
```

**Response:**
```json
{
  "summary": {
    "faithfulness_no_rerank": 0.8805,
    "faithfulness_with_reranker": 0.8950,
    "hit_rate_no_rerank": 0.90,
    "hit_rate_with_reranker": 0.90,
    "mmr_no_rerank": 0.90,
    "mmr_with_reranker": 0.90
  },
  "detailed_results": "./evaluation/ab_evaluation_results.xlsx"
}
```

## Evaluation System

Run A/B testing to compare performance with/without reranker:

```bash
python eval_system.py --dataset ./evaluation/golden_dataset.xlsx
```

### Evaluation Metrics

| Metric | Description | Range |
|--------|-------------|-------|
| **Faithfulness** | Is answer grounded in context? | 0-1 |
| **Hit Rate** | % of correct chunks retrieved | 0-1 |
| **MRR** | Mean Reciprocal Rank | 0-1 |
| **Chunk Rank** | Position of correct chunk | 1-N |

### Golden Dataset Format

Excel file (`evaluation/golden_dataset.xlsx`) with columns:

| Column | Description |
|--------|-------------|
| `question (用户问题)` | Test question |
| `true_chunk_id (切分文档ID)` | Ground truth chunk ID(s), semicolon separated |
| `type (单跳还是多跳)` | `factual` (single-hop) or `multi_hop` |
| `ground_truth_context` | Expected answer context |

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                      User Query                             │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                   Query Rewriter                            │
│            (Multi-query expansion)                          │
└──────────────────────┬──────────────────────────────────────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
   ┌──────────┐  ┌──────────┐  ┌──────────┐
   │  Vector  │  │   BM25   │  │ Knowledge│
   │  Search  │  │ Keyword  │  │  Graph   │
   │  (FAISS) │  │  Search  │  │  (DFS)   │
   └────┬─────┘  └────┬─────┘  └────┬─────┘
        │             │             │
        └─────────────┼─────────────┘
                      ▼
              ┌──────────────┐
              │   Fusion &   │
              │  Reranking   │
              └──────┬───────┘
                     ▼
              ┌──────────────┐
              │   LLM (Qwen) │
              │  Answer Gen  │
              └──────────────┘
```

## Configuration

Edit `config/config.py`:

```python
# LLM Settings
LLM_MODEL = "qwen-plus"           # Qwen model name
LLM_TEMPERATURE = 0.3               # Low temp for factual accuracy

# Retrieval Settings
SEARCH_K = 5                        # Number of retrieved chunks
RERANK_TOP_K = 5                    # Top-K after reranking
ENABLE_STRUCTURED_SEARCH = True     # Enable structured data search

# Embedding Settings
EMBEDDING_MODEL = "BAAI/bge-large-zh-v1.5"

# Chunk Settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
```

## Project Structure for Open Source

```
rag_document_system/
├── .trae/
│   └── skills/
│       └── graph-rag-veterans/
│           └── SKILL.md           # This skill definition
├── api_server.py                  # FastAPI REST API server
├── main.py                        # CLI entry point
├── eval_system.py                 # A/B evaluation framework
├── export_chunks.py               # Export chunk IDs for golden dataset
├── config/
│   ├── config.py                  # Main configuration
│   └── __init__.py
├── src/
│   ├── embeddings.py              # BGE embedding model
│   ├── vectorstore.py             # FAISS vector store manager
│   ├── document_processor.py      # Doc processing & structure splitting
│   ├── doc_cleaner.py             # Red-header doc cleaning
│   ├── doc_classifier.py          # Document type classification
│   ├── graph_rag_chain.py         # Graph RAG query chain
│   ├── rag_chain.py               # Basic RAG chain
│   ├── reranker.py                # Cross-encoder reranker
│   ├── hybrid_retriever.py        # BM25 + Vector fusion
│   ├── bm25_retriever.py          # BM25 keyword search
│   ├── query_rewriter.py          # Multi-query expansion
│   ├── knowledge_graph.py         # JSON-based knowledge graph (DFS)
│   ├── structured_parser.py       # Table/form parsing
│   ├── structured_store.py        # SQLite structured data store
│   └── __init__.py
├── documents/                     # Sample government documents
├── vector_db/                     # Generated indexes (gitignored)
│   ├── index.faiss
│   ├── index.pkl
│   ├── bm25/bm25_index.pkl
│   ├── knowledge_graph.json
│   └── structured_data.db
├── evaluation/                    # Evaluation tools & results
│   ├── golden_dataset.xlsx        # Golden QA dataset template
│   ├── ab_evaluation_results.xlsx
│   └── ab_evaluation_detailed.json
├── .env                           # API keys (gitignored)
├── .gitignore
├── requirements.txt
├── README.md
└── LICENSE
```

## Domain-Specific Features

### Red Header Document Cleaning
Automatically cleans Chinese government "red header" (红头文件) documents:
- Removes document numbers, headers, footers
- Strips page markers (- 1 -, - 2 -)
- Extracts metadata (document number, title, date)

### Structure-Based Splitting
Intelligently splits documents by:
- Chapter headers (第X章)
- Article numbers (第X条)
- Numbered lists (一、二、三...)
- Section titles

### Knowledge Graph Multi-Hop
DFS traversal for complex queries requiring multiple relation hops:
```
Query: "因公负伤的退役军人评残需要什么材料？"
→ Entity: 因公负伤 → Relation: 适用条件 → Entity: 评残申请
→ Entity: 评残申请 → Relation: 所需材料 → Answer
```

## Tips for Best Results

1. **Use specific terminology**: "光荣院床位要求" > "光荣院怎么样"
2. **Reference exact policy names**: "《光荣院管理办法》" improves retrieval
3. **For multi-hop questions**: Enable `use_graph=True` for better reasoning
4. **For precise figures**: Use `use_reranker=True` to re-rank results

## Limitations

- Requires DashScope API Key (Alibaba Cloud)
- Currently optimized for Chinese veterans affairs domain
- Knowledge graph uses JSON storage (suitable for <1000 docs, consider Neo4j for scale)
