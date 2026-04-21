import sys
import os
import pickle
from pathlib import Path
from typing import List
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
import jieba

sys.path.append("..")

from config import config

class BM25Retriever:
    def __init__(self):
        self.bm25 = None
        self.documents = []
        self.tokenized_corpus = []
        
    def fit(self, documents: List[Document]):
        print(f"Building BM25 index for {len(documents)} documents...")
        
        self.documents = documents
        
        self.tokenized_corpus = []
        for doc in documents:
            tokens = list(jieba.cut(doc.page_content))
            self.tokenized_corpus.append(tokens)
        
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print("BM25 index built successfully!")
        
    def search(self, query: str, top_k: int = 5) -> List[tuple[Document, float]]:
        if self.bm25 is None:
            raise ValueError("BM25 index not built. Call fit() first.")
        
        query_tokens = list(jieba.cut(query))
        
        scores = self.bm25.get_scores(query_tokens)
        
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.documents[idx], scores[idx]))
        
        return results
    
    def save(self, path: str):
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        with open(save_path / "bm25_index.pkl", "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "tokenized_corpus": self.tokenized_corpus,
            }, f)
        
        print(f"BM25 index saved to {save_path}")
    
    def load(self, path: str):
        load_path = Path(path)
        index_file = load_path / "bm25_index.pkl"
        
        if not index_file.exists():
            raise FileNotFoundError(f"BM25 index not found at {index_file}")
        
        with open(index_file, "rb") as f:
            data = pickle.load(f)
        
        self.documents = data["documents"]
        self.tokenized_corpus = data["tokenized_corpus"]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        print(f"BM25 index loaded from {load_path}")

if __name__ == "__main__":
    test_docs = [
        Document(page_content="RAG是检索增强生成技术", metadata={"source": "test1"}),
        Document(page_content="机器学习是人工智能的分支", metadata={"source": "test2"}),
        Document(page_content="深度学习使用神经网络", metadata={"source": "test3"}),
    ]
    
    retriever = BM25Retriever()
    retriever.fit(test_docs)
    
    results = retriever.search("什么是RAG", top_k=2)
    
    print("\nSearch Results:")
    for doc, score in results:
        print(f"Score: {score:.4f} | Content: {doc.page_content}")
