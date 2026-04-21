import sys
import os
from typing import List
from sentence_transformers import CrossEncoder

from langchain_core.documents import Document

sys.path.append("..")

from config import config

class Reranker:
    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.RERANK_MODEL_NAME
        self.reranker = None
        self._load_model()
    
    def _load_model(self):
        print(f"Loading reranker model: {self.model_name}")
        
        try:
            self.reranker = CrossEncoder(
                model_name=self.model_name,
                max_length=512,
            )
            print("Reranker model loaded successfully!")
        except Exception as e:
            print(f"Failed to load reranker: {e}")
            print("Reranking will be disabled.")
    
    def rerank(self, query: str, documents: List[Document], top_k: int = None) -> List[Document]:
        if self.reranker is None:
            return documents[:top_k] if top_k else documents
        
        top_k = top_k or config.RERANK_TOP_K
        
        pairs = [(query, doc.page_content) for doc in documents]
        
        scores = self.reranker.predict(pairs)
        
        ranked_results = list(zip(documents, scores))
        ranked_results.sort(key=lambda x: x[1], reverse=True)
        
        return ranked_results[:top_k]

    
    def rerank_with_scores(self, query: str, documents: List[Document], top_k: int = None) -> List[tuple[Document, float]]:
        if self.reranker is None:
            return [(doc, 1.0) for doc in documents[:top_k]]
        
        top_k = top_k or config.RERANK_TOP_K
        
        pairs = [(query, doc.page_content) for doc in documents]
        
        scores = self.reranker.predict(pairs)
        
        ranked_results = list(zip(documents, scores))
        ranked_results.sort(key=lambda x: x[1], reverse=True)
        
        return ranked_results[:top_k]

if __name__ == "__main__":
    reranker = Reranker()
    
    test_docs = [
        Document(page_content="RAG是检索增强生成技术", metadata={"source": "test1"}),
        Document(page_content="机器学习是人工智能的分支", metadata={"source": "test2"}),
        Document(page_content="深度学习使用神经网络", metadata={"source": "test3"}),
    ]
    
    query = "什么是RAG"
    results = reranker.rerank(query, test_docs, top_k=2)
    
    print("\nReranked Results:")
    for doc, score in reranker.rerank_with_scores(query, test_docs, top_k=2):
        print(f"Score: {score:.4f} | Content: {doc.page_content}")
