# -*- coding: utf-8 -*-
import sys
import os

import streamlit as st
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import config
from main import RAGDocumentSystem
from src.document_processor import DocumentProcessor

st.set_page_config(
    page_title="退伍军人事务管理局 - Graph RAG 系统",
    page_icon="🎖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def resolve_api_key():
    key = os.getenv("DASHSCOPE_API_KEY", "")
    if not key:
        env_file = Path(__file__).parent / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if k.strip() == "DASHSCOPE_API_KEY":
                        key = v.strip().strip("\"'")
                        break
    return key

def check_vector_index_exists():
    index_path = config.VECTOR_DB_DIR / "index.faiss"
    return index_path.exists()

def get_or_init_system(api_key: str, use_query_rewrite: bool = False, use_graph: bool = True):
    if st.session_state.get("rag_system") is None:
        system = RAGDocumentSystem(
            api_key=api_key,
            use_query_rewrite=use_query_rewrite,
            use_graph=use_graph
        )
        st.session_state.rag_system = system
    return st.session_state.rag_system

default_api_key = resolve_api_key()

st.title("🎖️ 退伍军人事务管理局 - Graph RAG 系统")

if check_vector_index_exists():
    st.success("✅ 检测到已有向量索引，可直接提问！")
else:
    st.info("ℹ️ 尚未检测到向量索引，请先上传文档或摄入已有目录")
st.markdown("---")

with st.sidebar:
    st.header("⚙️ 系统配置")
    
    api_key = st.text_input(
        "DashScope API Key",
        type="password",
        help="从 https://dashscope.console.aliyun.com/ 获取",
        value=default_api_key,
        placeholder="sk-xxxxxxxx..." if not default_api_key else "已配置（可修改）"
    )
    
    if default_api_key and not api_key:
        api_key = default_api_key
    
    st.markdown("---")
    st.subheader("🔧 高级选项")
    
    use_graph = st.checkbox("启用知识图谱", value=True, help="使用 Graph RAG 增强检索")
    use_query_rewrite = st.checkbox("启用查询改写", value=False, help="优化用户查询")
    
    has_index = check_vector_index_exists()
    is_ready = st.session_state.get("system_ready", False)
    
    st.markdown("---")
    st.subheader("🔋 系统状态")
    
    if is_ready:
        st.success("🟢 系统就绪，可以提问")
    elif has_index and api_key:
        st.warning("🟡 索引已存在，首次提问时自动初始化")
    elif not has_index:
        st.error("🔴 需要先摄入文档")
    elif not api_key:
        st.error("🔴 需要输入 API Key")
    
    st.markdown("---")
    st.header("📁 文档管理")
    
    uploaded_files = st.file_uploader(
        "上传文档 (PDF/TXT/DOCX/XLSX)",
        type=["pdf", "txt", "docx", "xlsx"],
        accept_multiple_files=True,
        help="支持批量上传多个文档"
    )
    
    if st.button("📥 摄入文档", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("请先上传文档!")
        elif not api_key:
            st.error("⚠️ 请先输入 API Key!")
        else:
            with st.spinner("正在处理文档..."):
                system = get_or_init_system(api_key, use_query_rewrite, use_graph)
                temp_dir = Path(config.DOCUMENTS_DIR) / "temp_uploads"
                temp_dir.mkdir(exist_ok=True)
                
                success_count = 0
                for uploaded_file in uploaded_files:
                    file_path = temp_dir / uploaded_file.name
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getvalue())
                    
                    try:
                        result = system.ingest_documents(
                            file_path=str(file_path),
                            build_graph=use_graph
                        )
                        if result:
                            success_count += 1
                    except Exception as e:
                        st.error(f"处理 {uploaded_file.name} 失败: {e}")
                    finally:
                        if file_path.exists():
                            os.remove(file_path)
                
                if success_count > 0:
                    st.success(f"✅ 成功摄入 {success_count} 个文档!")
                    st.session_state.system_ready = False
                    st.session_state.rag_system = None
                    st.rerun()
                else:
                    st.error("❌ 文档处理失败，请检查文件格式")
    
    ingest_existing = st.button("📂 摄入已有文档目录", use_container_width=True)
    if ingest_existing:
        if not api_key:
            st.error("⚠️ 请先输入 API Key!")
        else:
            with st.spinner("正在摄入 documents 目录中的文档..."):
                try:
                    system = get_or_init_system(api_key, use_query_rewrite, use_graph)
                    result = system.ingest_documents(
                        directory=str(config.DOCUMENTS_DIR),
                        build_graph=use_graph
                    )
                    if result:
                        st.success("✅ 文档目录摄入成功!")
                        st.session_state.system_ready = False
                        st.session_state.rag_system = None
                        st.rerun()
                    else:
                        st.warning("⚠️ 目录中没有找到可处理的文档")
                except Exception as e:
                    st.error(f"❌ 摄入失败: {e}")
    
    st.markdown("---")
    
    if st.button("🔄 重置系统", use_container_width=True):
        for key in ["rag_system", "system_ready", "messages"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()
    
    st.markdown("---")
    with st.expander("📖 使用说明"):
        st.markdown("""
### 使用步骤
1. **输入 API Key**（或提前配置在 .env 文件中）
2. **摄入文档** — 上传文件 或 点击「摄入已有目录」
3. **开始提问** — 在右侧聊天框输入问题

### 功能特点
- ✅ **结构化文档解析**：支持表格、表单数据
- ✅ **知识图谱增强**：Graph RAG 智能检索
- ✅ **文档分类**：自动识别政策、指南、表格等
- ✅ **来源追溯**：回答附带政策依据

### 获取 API Key
1. 访问 https://dashscope.console.aliyun.com/
2. 注册/登录阿里云账号
3. 创建 API Key 并复制
        """)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "system_ready" not in st.session_state:
    st.session_state.system_ready = False

col_chat, col_source = st.columns([3, 2])

with col_chat:
    st.header("💬 智能对话")
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if prompt := st.chat_input("请输入您的问题..."):
        if not api_key:
            st.error("⚠️ 请先在左侧输入 DashScope API Key")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            if not st.session_state.system_ready:
                with st.status("正在初始化 Graph RAG 系统...", expanded=True) as status:
                    st.write("1. 初始化系统...")
                    try:
                        system = get_or_init_system(api_key, use_query_rewrite, use_graph)
                        
                        st.write("2. 加载向量索引...")
                        loaded = system.load_existing_index()
                        
                        if not loaded:
                            status.update(label="❌ 没有找到向量索引，请先摄入文档!", state="error")
                            st.session_state.system_ready = False
                        else:
                            st.write("3. 初始化 Graph RAG 链...")
                            system.initialize_rag()
                            st.session_state.system_ready = True
                            status.update(label="✅ 系统初始化成功!", state="complete")
                    except ValueError as e:
                        status.update(label=f"❌ {str(e)}", state="error")
                        st.session_state.system_ready = False
                    except Exception as e:
                        status.update(label=f"❌ 初始化失败: {str(e)}", state="error")
                        st.session_state.system_ready = False
            
            if st.session_state.system_ready:
                with st.chat_message("assistant"):
                    with st.spinner("思考中..."):
                        try:
                            system = st.session_state.rag_system
                            result = system.query(prompt)
                            answer = result.get("answer", "抱歉，无法生成回答")
                            source_docs = result.get("source_documents", [])
                            sources = result.get("sources", [])
                            graph_context = result.get("graph_context", "")
                            
                            st.markdown(answer)
                            
                            if graph_context:
                                with st.expander("🔍 知识图谱信息", expanded=False):
                                    st.text(graph_context)
                            
                            chunk_ids = result.get("chunk_ids", [])
                            
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": answer,
                                "sources": source_docs,
                                "source_labels": sources,
                                "chunk_ids": chunk_ids
                            })
                        except Exception as e:
                            error_msg = f"❌ 发生错误: {str(e)}"
                            st.error(error_msg)
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": error_msg
                            })
            else:
                with st.chat_message("assistant"):
                    st.error("⚠️ 系统未就绪，请先摄入文档或检查API Key")

with col_source:
    st.header("📄 参考来源")
    
    last_assistant_msg = None
    for msg in reversed(st.session_state.messages):
        if msg["role"] == "assistant" and "sources" in msg:
            last_assistant_msg = msg
            break
    
    if last_assistant_msg and last_assistant_msg.get("sources"):
        source_labels = last_assistant_msg.get("source_labels", [])
        chunk_ids = last_assistant_msg.get("chunk_ids", [])
        for i, doc in enumerate(last_assistant_msg["sources"], 1):
            label = source_labels[i-1] if i-1 < len(source_labels) else f"来源 {i}"
            chunk_id = chunk_ids[i-1] if i-1 < len(chunk_ids) else f"chunk_{i}"
            with st.expander(f"📑 {label}", expanded=False):
                st.text(f"Chunk ID: {chunk_id}")
                st.text(f"来源: {doc.metadata.get('source', '未知')}")
                st.text(f"分类: {doc.metadata.get('doc_category', '未知')}")
                if doc.metadata.get('section_title'):
                    st.text(f"章节: {doc.metadata.get('section_title')}")
                st.markdown("**内容摘要:**")
                st.info(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))
    else:
        st.info("💡 提问后，参考文档将显示在这里")
