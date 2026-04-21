# -*- coding: utf-8 -*-
"""
Graph RAG Veterans Affairs - FastAPI REST API Server

A production-ready API for the Veterans Affairs Bureau policy Q&A system.
Provides endpoints for document ingestion, querying, and evaluation.
"""

from __future__ import annotations
import sys
import os
import time
import traceback
from pathlib import Path
from typing import Optional, List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

app = FastAPI(
    title="Graph RAG Veterans Affairs API",
    description="""
    ## 退伍军人事务管理局 Graph RAG 文档问答系统 API
    
    A production-ready Graph RAG system for Chinese veterans affairs policy documents.
    
    ### Features
    - **Vector Search**: FAISS + BGE embeddings for semantic retrieval
    - **Knowledge Graph**: DFS-based multi-hop reasoning
    - **Hybrid Retrieval**: BM25 + Vector fusion
    - **Reranker**: Cross-encoder re-ranking
    - **Document Cleaning**: Red-header government document processing
    
    ### Quick Start
    1. Set `DASHSCOPE_API_KEY` environment variable
    2. Ingest documents via `POST /api/ingest`
    3. Query via `POST /api/query`
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_system = None


def load_api_key() -> str:
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    if not api_key:
        env_file = Path(os.path.dirname(os.path.abspath(__file__))) / ".env"
        if env_file.exists():
            with open(env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("DASHSCOPE_API_KEY="):
                        api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
    return api_key


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_system
    print("=" * 60)
    print("Initializing Graph RAG System...")
    print("=" * 60)
    
    api_key = load_api_key()
    
    if not api_key:
        print("[WARNING] No API key found. Set DASHSCOPE_API_KEY or create .env file")
        rag_system = None
    else:
        try:
            from main import RAGDocumentSystem
            rag_system = RAGDocumentSystem(
                api_key=api_key,
                use_graph=True,
                use_query_rewrite=True
            )
            
            vector_db_path = Path(os.path.dirname(os.path.abspath(__file__))) / "vector_db"
            if (vector_db_path / "index.faiss").exists():
                rag_system.load_existing_index()
                rag_system.initialize_rag()
                print("[OK] System initialized with existing index")
            else:
                print("[INFO] No existing index found. Please ingest documents first.")
                rag_system.initialize_rag()
                
        except Exception as e:
            print(f"[ERROR] Failed to initialize: {e}")
            rag_system = None
    
    yield
    
    print("\nShutting down...")


app.router.lifespan_context = lifespan


# ==================== Request/Response Models ====================

class QueryRequest(BaseModel):
    question: str = Field(..., description="Natural language question about veterans affairs policy")
    use_reranker: bool = Field(default=True, description="Enable cross-encoder reranking")
    use_graph: bool = Field(default=True, description="Enable knowledge graph reasoning")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of retrieved chunks")


class QueryResponse(BaseModel):
    answer: str
    chunk_ids: List[str]
    sources: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    success: bool = True
    error: Optional[str] = None


class IngestRequest(BaseModel):
    file_path: str = Field(..., description="Path to document file or directory")
    build_graph: bool = Field(default=True, description="Build knowledge graph after ingestion")


class IngestResponse(BaseModel):
    success: bool
    chunks_created: int = 0
    structured_records: int = 0
    graph_entities: int = 0
    message: str
    error: Optional[str] = None


class StatusResponse(BaseModel):
    status: str
    vector_db_loaded: bool
    total_chunks: int = 0
    knowledge_graph_entities: int = 0
    supported_formats: List[str]
    api_configured: bool


class EvalRequest(BaseModel):
    dataset_path: str = Field(default="./evaluation/golden_dataset.xlsx", description="Path to golden dataset")
    metrics: List[str] = Field(default=["faithfulness", "hit_rate", "mmr", "chunk_rank"])


class EvalResponse(BaseModel):
    summary: Dict[str, float]
    detailed_results_path: str
    total_questions: int
    success: bool
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float


# ==================== API Endpoints ====================

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if rag_system else "degraded",
        version="1.0.0",
        uptime_seconds=time.time()
    )


@app.get("/api/status", response_model=StatusResponse, tags=["System"])
async def get_status():
    """Get system status and statistics."""
    if not rag_system or not rag_system.vector_store_manager:
        return StatusResponse(
            status="not_initialized",
            vector_db_loaded=False,
            total_chunks=0,
            knowledge_graph_entities=0,
            supported_formats=["pdf", "docx", "xlsx", "xls", "txt"],
            api_configured=bool(load_api_key())
        )
    
    total_chunks = 0
    if rag_system.vector_store_manager and rag_system.vector_store_manager.vector_store:
        try:
            total_chunks = rag_system.vector_store_manager.vector_store.index.ntotal
        except:
            pass
    
    kg_entities = 0
    if rag_system.knowledge_graph and rag_system.knowledge_graph.graph:
        kg_entities = len(rag_system.knowledge_graph.graph.get("entities", []))
    
    return StatusResponse(
        status="ready",
        vector_db_loaded=True,
        total_chunks=total_chunks,
        knowledge_graph_entities=kg_entities,
        supported_formats=["pdf", "docx", "xlsx", "xls", "txt"],
        api_configured=bool(load_api_key())
    )


@app.post("/api/query", response_model=QueryResponse, tags=["Query"])
async def query_document(request: QueryRequest):
    """
    Query the RAG system with a natural language question.
    
    Returns an answer based on the ingested policy documents, along with
    source chunks and metadata for traceability.
    """
    if not rag_system:
        raise HTTPException(status_code=503, detail="System not initialized. Please check API key configuration.")
    
    if not rag_system.rag_chain:
        raise HTTPException(status_code=503, detail="RAG pipeline not ready. Please ingest documents first.")
    
    start_time = time.time()
    
    try:
        result = rag_system.query(request.question)
        
        latency_ms = (time.time() - start_time) * 1000
        
        sources = []
        context_chunks = result.get("context_chunks", [])
        for chunk in context_chunks:
            if isinstance(chunk, dict):
                sources.append({
                    "content": chunk.get("page_content", "")[:200],
                    "score": chunk.get("score", 0),
                    "chunk_id": chunk.get("chunk_id", "")
                })
            elif hasattr(chunk, 'page_content'):
                sources.append({
                    "content": chunk.page_content[:200],
                    "score": getattr(chunk, 'score', 0),
                    "chunk_id": getattr(chunk, 'chunk_id', '')
                })
        
        return QueryResponse(
            answer=result.get("answer", ""),
            chunk_ids=result.get("chunk_ids", []),
            sources=sources,
            metadata={
                "model": "qwen-plus",
                "retrieval_method": "hybrid" if request.use_reranker else "vector_only",
                "use_graph": request.use_graph,
                "latency_ms": round(latency_ms, 2),
                "top_k": request.top_k
            }
        )
        
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.post("/api/ingest", response_model=IngestResponse, tags=["Document"])
async def ingest_document(request: IngestRequest):
    """
    Ingest a document or directory of documents into the system.
    
    Supports PDF, DOCX, XLSX, and TXT files.
    Automatically cleans red-header government documents and builds
    structure-aware chunks.
    """
    if not rag_system:
        raise HTTPException(status_code=503, detail="System not initialized.")
    
    try:
        path_obj = Path(request.file_path)
        if not path_obj.exists():
            raise HTTPException(status_code=404, detail=f"Path not found: {request.file_path}")
        
        success = rag_system.ingest_documents(
            file_path=request.file_path if path_obj.is_file() else None,
            directory=request.file_path if path_obj.is_dir() else None,
            build_graph=request.build_graph
        )
        
        chunks_count = 0
        if rag_system.vector_store_manager and rag_system.vector_store_manager.vector_store:
            try:
                chunks_count = rag_system.vector_store_manager.vector_store.index.ntotal
            except:
                pass
        
        kg_entities = 0
        if rag_system.knowledge_graph and rag_system.knowledge_graph.graph:
            kg_entities = len(rag_system.knowledge_graph.graph.get("entities", []))
        
        return IngestResponse(
            success=success,
            chunks_created=chunks_count,
            structured_records=0,
            graph_entities=kg_entities,
            message="Document ingested successfully" if success else "Ingestion failed"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/api/eval", response_model=EvalResponse, tags=["Evaluation"])
async def run_evaluation(request: EvalRequest = None):
    """
    Run A/B evaluation comparing performance with/without reranker.
    
    Requires a golden dataset Excel file with questions and ground truth chunk IDs.
    Returns faithfulness, hit rate, MRR, and chunk rank metrics.
    """
    if not rag_system:
        raise HTTPException(status_code=503, detail="System not initialized.")
    
    dataset_path = request.dataset_path if request else "./evaluation/golden_dataset.xlsx"
    
    if not Path(dataset_path).exists():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_path}")
    
    try:
        from eval_system import run_ab_evaluation
        
        api_key = load_api_key()
        run_ab_evaluation(dataset_path, api_key=api_key)
        
        import json
        eval_dir = Path(dataset_path).parent
        detailed_json = eval_dir / "ab_evaluation_detailed.json"
        
        summary = {}
        total_q = 0
        
        if detailed_json.exists():
            with open(detailed_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            total_q = len(data)
            metrics_n = {}
            metrics_w = {}
            
            for item in data:
                for key in ["faith_no_rerank", "faith_with_rerank", 
                           "hit_rate_no_rerank", "hit_rate_with_rerank",
                           "mmr_no_rerank", "mmr_with_rerank"]:
                    val = item.get(key, 0)
                    if key.endswith("_no_rerank"):
                        metrics_n.setdefault(key, []).append(val)
                    elif key.endswith("_with_rerank"):
                        metrics_w.setdefault(key, []).append(val)
            
            for k, v in metrics_n.items():
                summary[k] = round(sum(v) / len(v), 4) if v else 0
            for k, v in metrics_w.items():
                summary[k] = round(sum(v) / len(v), 4) if v else 0
        
        return EvalResponse(
            summary=summary,
            detailed_results_path=str(eval_dir / "ab_evaluation_results.xlsx"),
            total_questions=total_q,
            success=True
        )
        
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


@app.delete("/api/clear-cache", tags=["System"])
async def clear_cache():
    """Clear Python cache files to force module reload."""
    import shutil
    cache_dirs = [
        Path(os.path.dirname(os.path.abspath(__file__))) / "__pycache__",
        Path(os.path.dirname(os.path.abspath(__file__))) / "src" / "__pycache__",
        Path(os.path.dirname(os.path.abspath(__file__))) / "config" / "__pycache__",
    ]
    
    cleared = 0
    for d in cache_dirs:
        if d.exists():
            shutil.rmtree(d)
            cleared += 1
    
    return {"message": f"Cleared {cached} cache directories", "cleared": cleared}


# ==================== Main Entry Point ====================

if __name__ == "__main__":
    import argparse
    import uvicorn
    
    parser = argparse.ArgumentParser(description="Graph RAG Veterans Affairs API Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address")
    parser.add_argument("--port", type=int, default=8000, help="Port number")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()
    
    print(f"""
╔══════════════════════════════════════════════════════════╗
║         Graph RAG Veterans Affairs API Server           ║
╠══════════════════════════════════════════════════════════╣
║  Local:   http://{host}:{port}                          ║
║  Docs:    http://{host}:{port}/docs                      ║
║  ReDoc:   http://{host}:{port}/redoc                     ║
╚══════════════════════════════════════════════════════════╝
""".format(host=args.host, port=args.port))
    
    uvicorn.run(
        "api_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )
