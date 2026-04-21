from __future__ import annotations
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from src.document_processor import DocumentProcessor
from src.vectorstore import VectorStoreManager
from src.graph_rag_chain import GraphRAGChain
from src.structured_parser import StructuredDocumentParser
from src.structured_store import StructuredDataStore
from src.knowledge_graph import KnowledgeGraph
from langchain_core.documents import Document

class RAGDocumentSystem:
    def __init__(self, api_key: str = None, use_query_rewrite: bool = False, use_graph: bool = True):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        self.use_query_rewrite = use_query_rewrite
        self.use_graph = use_graph
        self.doc_processor = DocumentProcessor()
        self.structured_parser = StructuredDocumentParser()
        self.structured_store = None
        self.vector_store_manager = None
        self.rag_chain = None
        self.knowledge_graph = None
        
    def ingest_documents(self, file_path: str = None, directory: str = None, build_graph: bool = True):
        print("=" * 50)
        print("开始文档摄入流程")
        print("=" * 50)
        
        text_documents = []
        structured_documents = []
        
        if file_path:
            path = file_path
        elif directory:
            path = directory
        else:
            path = str(config.DOCUMENTS_DIR)
        
        from pathlib import Path
        file_path_obj = Path(path)
        
        if file_path_obj.is_file():
            text_docs = self.doc_processor.process_document(path)
            text_documents.extend(text_docs)
            
            structured_docs = self.structured_parser.parse_file(path)
            structured_documents.extend(structured_docs)
            
        elif file_path_obj.is_dir():
            for item in file_path_obj.rglob('*'):
                if item.is_file():
                    text_docs = self.doc_processor.process_document(str(item))
                    text_documents.extend(text_docs)
                    
                    structured_docs = self.structured_parser.parse_file(str(item))
                    structured_documents.extend(structured_docs)
        else:
            print(f"路径不存在：{path}")
            return False
        
        print(f"\n处理完成:")
        print(f"  - 文本文档：{len(text_documents)} 个文本块")
        print(f"  - 结构化数据：{len(structured_documents)} 条记录")
        
        if text_documents:
            print(f"\n[1/3] 构建向量库...")
            self.vector_store_manager = VectorStoreManager()
            self.vector_store_manager.create_vector_store(text_documents)
            self.vector_store_manager.save_vector_store()
        
        if structured_documents:
            print(f"\n[2/3] 存储结构化数据...")
            self.structured_store = StructuredDataStore()
            count = self.structured_store.insert_documents(structured_documents)
            print(f"  存入 {count} 条结构化记录")
        
        if build_graph and text_documents and self.use_graph:
            print(f"\n[3/3] 构建知识图谱...")
            self.knowledge_graph = KnowledgeGraph(api_key=self.api_key)
            self.knowledge_graph.build_from_documents(text_documents)
        
        print("\n文档摄入完成!")
        return True
    
    def load_existing_index(self):
        print("正在加载已有的向量索引...")
        self.vector_store_manager = VectorStoreManager()
        try:
            self.vector_store_manager.load_vector_store()
            print("向量索引加载成功!")
            return True
        except Exception as e:
            print(f"加载向量索引失败: {e}")
            return False
    
    def initialize_rag(self):
        if not self.api_key:
            raise ValueError(
                "\n" + "=" * 60 + "\n"
                "请提供 DashScope API Key!\n"
                "获取方式:\n"
                "1. 访问 https://dashscope.console.aliyun.com/\n"
                "2. 注册并获取 API Key\n"
                "3. 设置环境变量：set DASHSCOPE_API_KEY=your-api-key (Windows)\n"
                "   或 export DASHSCOPE_API_KEY='your-api-key' (Linux/Mac)\n"
                "=" * 60
            )
        
        if self.vector_store_manager is None or self.vector_store_manager.vector_store is None:
            if not self.load_existing_index():
                raise ValueError("请先摄入文档!")
        
        self.rag_chain = GraphRAGChain(
            api_key=self.api_key,
            use_query_rewrite=self.use_query_rewrite,
            use_structured=True,
            use_graph=self.use_graph
        )
        self.rag_chain.build_qa_chain(self.vector_store_manager.vector_store)
        print("\nGraph RAG 系统初始化完成!")
    
    def query(self, question: str) -> dict:
        if self.rag_chain is None:
            raise ValueError("RAG 系统未初始化，请先调用 initialize_rag()")
        
        return self.rag_chain.query(question)
    
    def interactive_mode(self):
        print("\n" + "=" * 50)
        print("退伍军人事务管理局 - Graph RAG 文档管理系统")
        print("输入 'quit' 或 'exit' 退出")
        print("=" * 50 + "\n")
        
        while True:
            try:
                question = input("\n请输入问题: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("感谢使用，再见!")
                    break
                
                if not question:
                    continue
                
                result = self.query(question)
                
            except KeyboardInterrupt:
                print("\n\n程序已中断")
                break
            except Exception as e:
                print(f"\n发生错误: {e}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="退伍军人事务管理局 Graph RAG 文档管理系统")
    parser.add_argument("--ingest", type=str, help="摄入文档（文件或目录路径）")
    parser.add_argument("--query", type=str, help="直接提问")
    parser.add_argument("--api-key", type=str, help="DashScope API Key")
    parser.add_argument("--no-graph", action="store_true", help="禁用知识图谱")
    
    args = parser.parse_args()
    
    system = RAGDocumentSystem(
        api_key=args.api_key,
        use_graph=not args.no_graph
    )
    
    try:
        if args.ingest:
            path = args.ingest
            if os.path.isfile(path):
                system.ingest_documents(file_path=path)
            elif os.path.isdir(path):
                system.ingest_documents(directory=path)
            else:
                print(f"路径不存在: {path}")
                return
        
        if args.query or not args.ingest:
            system.initialize_rag()
            
            if args.query:
                system.query(args.query)
            else:
                system.interactive_mode()
                
    except ValueError as e:
        print(e)

if __name__ == "__main__":
    main()
