import sys
import os
from typing import List, Dict, Tuple
from langchain_core.documents import Document

sys.path.append("..")

from config import config
from .vectorstore import VectorStoreManager
from .bm25_retriever import BM25Retriever
from .reranker import Reranker


class HybridRetriever:
    def __init__(self, use_keyword: bool = None, use_rerank: bool = None):
        self.use_keyword = use_keyword if use_keyword is not None else config.ENABLE_KEYWORD_SEARCH
        self.use_rerank = use_rerank if use_rerank is not None else config.ENABLE_RERANK
        
        self.vector_store_manager = None
        self.bm25_retriever = None
        self.reranker = None
        
        if self.use_keyword:
            self.bm25_retriever = BM25Retriever()
        
        if self.use_rerank:
            self.reranker = Reranker()
    
    def build_from_documents(self, documents: List[Document]):
        print("\nBuilding Hybrid Retriever...")
        
        print("  [1/2] Building FAISS vector store...")
        self.vector_store_manager = VectorStoreManager()
        self.vector_store_manager.create_vector_store(documents)
        self.vector_store_manager.save_vector_store()
        
        if self.use_keyword and self.bm25_retriever:
            print("  [2/2] Building BM25 index...")
            self.bm25_retriever.fit(documents)
            self.bm25_retriever.save(str(config.VECTOR_DB_DIR / "bm25"))
        
        print("Hybrid Retriever built successfully!")
    
    def load(self):
        print("\nLoading Hybrid Retriever...")
        
        print("  [1/2] Loading FAISS vector store...")
        self.vector_store_manager = VectorStoreManager()
        self.vector_store_manager.load_vector_store()
        
        if self.use_keyword and self.bm25_retriever:
            print("  [2/2] Loading BM25 index...")
            try:
                self.bm25_retriever.load(str(config.VECTOR_DB_DIR / "bm25"))
            except FileNotFoundError:
                print("  BM25 index not found, will build on first use")
        
        print("Hybrid Retriever loaded successfully!")
    
    @staticmethod
    def _get_doc_key(doc: Document) -> str:
        content_hash = hash(doc.page_content) & 0xFFFFFFFFFFFFFFFF
        source = doc.metadata.get('source', '')
        chunk_id = doc.metadata.get('chunk_id', '')
        return f"{content_hash}_{source}_{chunk_id}"
    
    def _rrf_fuse(self, ranked_lists: List[List[Document]], k: int = 60) -> List[Tuple[Document, float]]:
        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}
        
        for rank_list in ranked_lists:
            for rank, doc in enumerate(rank_list, start=1):
                key = self._get_doc_key(doc)
                doc_map[key] = doc
                
                rrf_score = 1.0 / (k + rank)
                rrf_scores[key] = rrf_scores.get(key, 0) + rrf_score
        
        sorted_results = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return [(doc_map[key], score) for key, score in sorted_results]
    
    def retrieve(self, query: str, top_k: int = None) -> List[Document]:
        top_k = top_k or config.SEARCH_K
        
        vector_docs = self.vector_store_manager.similarity_search(query, k=top_k * 3)
        
        if not self.use_keyword or not self.bm25_retriever:
            final_docs = vector_docs[:top_k]
        else:
            bm25_results = self.bm25_retriever.search(query, top_k=top_k * 3)
            bm25_docs = [doc for doc, _ in bm25_results]
            
            rrf_results = self._rrf_fuse([vector_docs, bm25_docs])
            final_docs = [doc for doc, _ in rrf_results[:top_k * 2]]
        
        if self.use_rerank and self.reranker:
            reranked = self.reranker.rerank_with_scores(query, final_docs, top_k=top_k)
            final_docs = [doc for doc, _ in reranked]
        
        return final_docs[:top_k]
    
    def retrieve_with_scores(self, query: str, top_k: int = None) -> List[Tuple[Document, float]]:
        top_k = top_k or config.SEARCH_K
        
        vector_docs = self.vector_store_manager.similarity_search(query, k=top_k * 3)
        
        if not self.use_keyword or not self.bm25_retriever:
            return [(doc, float(i + 1)) for i, doc in enumerate(vector_docs[:top_k])]
        
        bm25_results = self.bm25_retriever.search(query, top_k=top_k * 3)
        bm25_docs = [doc for doc, _ in bm25_results]
        
        rrf_results = self._rrf_fuse([vector_docs, bm25_docs])
        fused_docs = rrf_results[:top_k * 2]
        
        if self.use_rerank and self.reranker:
            return self.reranker.rerank_with_scores(
                query,
                [doc for doc, _ in fused_docs],
                top_k=top_k
            )
        
        return fused_docs[:top_k]


if __name__ == "__main__":
    print("Testing Hybrid Retriever with RRF Fusion...")
    
    test_docs = [
        Document(page_content="RAG是检索增强生成技术", metadata={"source": "test1"}),
        Document(page_content="机器学习是人工智能的分支", metadata={"source": "test2"}),
        Document(page_content="深度学习使用神经网络", metadata={"source": "test3"}),
        Document(page_content="RAG结合了检索和生成能力", metadata={"source": "test4"}),
        Document(page_content="机器学习包括深度学习和传统算法", metadata={"source": "test5"}),
    ]
    
    retriever = HybridRetriever(use_keyword=True, use_reranker=False)
    retriever.build_from_documents(test_docs)
    
    query = "什么是RAG"
    results = retriever.retrieve_with_scores(query, top_k=3)
    
    print(f"\nQuery: {query}")
    print("\nRRF Fused Results:")
    for i, (doc, score) in enumerate(results):
        print(f"  {i+1}. [RRF={score:.4f}] {doc.page_content}")
