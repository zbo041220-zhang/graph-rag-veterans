import sys
sys.path.append("..")

from config import config
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from .embeddings import get_embeddings
import os

class VectorStoreManager:
    def __init__(self):
        self.embeddings = get_embeddings()
        self.vector_store = None
        
    def create_vector_store(self, documents: list[Document]):
        print(f"正在创建FAISS向量库，文档数量: {len(documents)}")
        
        self.vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        print("FAISS向量库创建成功!")
        return self.vector_store
    
    def save_vector_store(self, path: str = None):
        if self.vector_store is None:
            raise ValueError("向量库未初始化，请先创建向量库")
        
        save_path = path or str(config.VECTOR_DB_DIR)
        os.makedirs(save_path, exist_ok=True)
        
        self.vector_store.save_local(save_path)
        print(f"向量库已保存到: {save_path}")
        
    def load_vector_store(self, path: str = None):
        load_path = path or str(config.VECTOR_DB_DIR)
        
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"向量库路径不存在: {load_path}")
        
        print(f"正在加载向量库: {load_path}")
        self.vector_store = FAISS.load_local(
            folder_path=load_path,
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True
        )
        print("向量库加载成功!")
        return self.vector_store
    
    def similarity_search(self, query: str, k: int = None):
        if self.vector_store is None:
            raise ValueError("向量库未初始化")
        
        k = k or config.SEARCH_K
        results = self.vector_store.similarity_search(query, k=k)
        return results
    
    def add_documents(self, documents: list[Document]):
        if self.vector_store is None:
            return self.create_vector_store(documents)
        
        self.vector_store.add_documents(documents)
        print(f"已添加 {len(documents)} 个文档到向量库")
        return self.vector_store

if __name__ == "__main__":
    vsm = VectorStoreManager()
    
    test_docs = [
        Document(page_content="这是一个测试文档", metadata={"source": "test"}),
        Document(page_content="RAG系统是检索增强生成系统", metadata={"source": "test"}),
    ]
    
    vsm.create_vector_store(test_docs)
    vsm.save_vector_store()
    
    vsm2 = VectorStoreManager()
    vsm2.load_vector_store()
    
    results = vsm2.similarity_search("什么是RAG")
    print(f"搜索结果: {results}")
