# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, 'D:/Trae_project/rag_document_system')

import os
from pathlib import Path
from main import RAGDocumentSystem
import pandas as pd


def load_api_key():
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    
    if not api_key:
        env_file = Path("D:/Trae_project/rag_document_system/.env")
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if k.strip() == "DASHSCOPE_API_KEY":
                        api_key = v.strip().strip("\"'")
                        break
    
    return api_key


def export_all_chunks():
    api_key = load_api_key()
    print(f"API Key: {api_key[:10]}..." if api_key else "API Key: 未找到!")
    
    system = RAGDocumentSystem(api_key=api_key)
    
    vector_db_path = Path("D:/Trae_project/rag_document_system/vector_db/index.faiss")
    print(f"\n检查向量库: {vector_db_path}")
    print(f"向量库存在: {vector_db_path.exists()}")
    
    if not vector_db_path.exists():
        print("\n错误: 向量库不存在! 请先运行:")
        print("  py -3 D:\\Trae_project\\rag_document_system\\main.py --ingest D:\\Trae_project\\rag_document_system\\documents")
        return pd.DataFrame()
    
    print("\n正在加载向量索引...")
    system.load_existing_index()
    
    print("正在初始化 RAG 系统...")
    system.initialize_rag()
    
    retriever = system.rag_chain._retriever
    
    all_docs = []
    
    print("\n正在遍历向量库中的所有 Chunk...")
    
    test_questions = [
        "光荣院",
        "军休干部", 
        "无军籍退休职工",
        "烈士",
        "伤残抚恤",
        "收养对象",
        "优待",
        "安置",
        "抚恤金",
        "评定",
        "管理办法",
        "退伍军人",
        "福利",
        "待遇"
    ]
    
    seen_chunks = set()
    
    for q in test_questions:
        try:
            docs = retriever.invoke(q)
            print(f"  查询 '{q}': 找到 {len(docs)} 个文档")
            
            for doc in docs:
                chunk_id = doc.metadata.get('chunk_id', '')
                source = doc.metadata.get('source', '')
                
                print(f"    - chunk_id: {chunk_id[:50] if chunk_id else '无'} | source: {source}")
                
                if not chunk_id:
                    print(f"      [警告] 该文档没有 chunk_id! 需要重新摄入文档")
                
                if chunk_id and chunk_id not in seen_chunks:
                    seen_chunks.add(chunk_id)
                    all_docs.append({
                        'chunk_id': chunk_id,
                        'source': source,
                        'doc_category': doc.metadata.get('doc_category', ''),
                        'section_title': doc.metadata.get('section_title', ''),
                        'content_preview': doc.page_content[:150].replace('\n', ' ')
                    })
        except Exception as e:
            print(f"  查询 '{q}' 失败: {e}")
    
    df = pd.DataFrame(all_docs)
    
    output_path = Path("D:/Trae_project/rag_document_system/evaluation/all_chunks_reference.xlsx")
    df.to_excel(output_path, index=False)
    
    print(f"\n{'='*60}")
    print(f"共导出 {len(df)} 个 Chunk (有 chunk_id 的)")
    print(f"已保存到: {output_path}")
    print('='*60)
    
    if len(df) == 0:
        print("\n[重要] 导出为 0 的原因:")
        print("  1. 向量库中的文档是在添加 chunk_id 功能之前摄入的")
        print("  2. 解决方法: 重新摄入文档以生成 chunk_id")
        print("")
        print("  请运行以下命令重新摄入文档:")
        print("  py -3 D:\\Trae_project\\rag_document_system\\main.py --ingest D:\\Trae_project\\rag_document_system\\documents")
    else:
        print("\nChunk ID 列表 (可直接复制到 golden_dataset.xlsx):")
        print("="*80)
        for i, row in df.iterrows():
            print(f"{row['chunk_id']}")


if __name__ == "__main__":
    export_all_chunks()
