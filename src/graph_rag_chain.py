import sys
sys.path.append("..")

from config import config
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from .vectorstore import VectorStoreManager
from .query_rewriter import QueryRewriter
from .structured_store import StructuredDataStore
from .knowledge_graph import KnowledgeGraph
import os

VETERANS_AFFAIRS_PROMPT = """你是退伍军人事务管理局智能客服助手，专门解答退伍军人相关政策、办事流程、福利待遇等问题。

回答要求：
1. 准确引用政策依据，格式为"根据《xxx》规定"
2. 回答要专业、规范、通俗易懂
3. 涉及办事流程时，请分步骤说明
4. 如果上下文中没有相关信息，请说"根据现有资料，我无法找到相关信息，建议您咨询当地退伍军人事务部门"
5. 回答末尾标注信息来源

上下文：
{context}

问题：{question}

请给出详细、准确的回答："""

GRAPH_RAG_PROMPT = """你是退伍军人事务管理局智能客服助手，专门解答退伍军人相关政策、办事流程、福利待遇等问题。

相关知识图谱信息：
{graph_context}

文档上下文：
{context}

问题：{question}

请结合知识图谱和文档内容，给出详细、准确的回答。回答要求：
1. 准确引用政策依据
2. 回答要专业、规范、通俗易懂
3. 涉及办事流程时，请分步骤说明
4. 回答末尾标注信息来源"""

class GraphRAGChain:
    def __init__(self, api_key: str = None, use_query_rewrite: bool = False, use_structured: bool = True, use_graph: bool = True):
        self.api_key = api_key or config.DASHSCOPE_API_KEY
        if not self.api_key:
            raise ValueError(
                "请提供 DashScope API Key!\n"
                "获取方式:\n"
                "1. 访问 https://dashscope.console.aliyun.com/\n"
                "2. 注册并获取 API Key\n"
                "3. 设置环境变量：export DASHSCOPE_API_KEY='your-api-key'\n"
                "或在代码中传入 api_key 参数"
            )
        
        self.llm = self._init_qwen_llm()
        self.vector_store_manager = VectorStoreManager()
        self.structured_store = None
        self.knowledge_graph = None
        self.qa_chain = None
        self.use_query_rewrite = use_query_rewrite
        self.use_structured = use_structured
        self.use_graph = use_graph
        self.query_rewriter = None
        
        if use_query_rewrite:
            print("初始化查询改写器...")
            self.query_rewriter = QueryRewriter(api_key=self.api_key)
        
        if use_structured:
            print("初始化结构化数据存储...")
            self.structured_store = StructuredDataStore()
        
        if use_graph:
            print("初始化知识图谱...")
            self.knowledge_graph = KnowledgeGraph(api_key=self.api_key)
        
    def _init_qwen_llm(self):
        print(f"正在初始化千问模型：{config.QWEN_MODEL_NAME}")
        
        llm = ChatOpenAI(
            model=config.QWEN_MODEL_NAME,
            api_key=self.api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=config.LLM_TEMPERATURE,
        )
        print(f"千问模型初始化成功! (Temperature: {config.LLM_TEMPERATURE})")
        return llm
    
    def build_qa_chain(self, vector_store=None):
        if vector_store:
            self.vector_store_manager.vector_store = vector_store
        
        if self.vector_store_manager.vector_store is None:
            raise ValueError("向量库未初始化，请先加载或创建向量库")
        
        print("正在构建 Graph RAG 问答链...")
        
        retriever = self.vector_store_manager.vector_store.as_retriever(
            search_kwargs={"k": config.SEARCH_K}
        )
        
        self._retriever = retriever
        print("Graph RAG 问答链构建成功!")
        return True
    
    def _format_source(self, doc: Document) -> str:
        source = doc.metadata.get('source', '未知来源')
        page = doc.metadata.get('page', '')
        doc_type = doc.metadata.get('doc_type', '')
        
        if doc_type:
            return f"[{doc_type}] {source}" + (f" 第{page}页" if page else "")
        return f"{source}" + (f" 第{page}页" if page else "")
    
    def _get_graph_context(self, query: str) -> str:
        if not self.knowledge_graph:
            return ""
        
        entities = self.knowledge_graph.search_entities(query, top_k=3)
        
        if not entities:
            return ""
        
        subgraph = self.knowledge_graph.get_subgraph(entities)
        
        graph_context_parts = []
        
        for entity_name in entities[:3]:
            entity_info = self.knowledge_graph.query_entity(entity_name, depth=1)
            if entity_info['entity']:
                graph_context_parts.append(f"实体：{entity_name}")
                for rel in entity_info['relations'][:5]:
                    graph_context_parts.append(f"  - {rel['head']} -> {rel['relation']} -> {rel['tail']}")
        
        return "\n".join(graph_context_parts)
    
    def query(self, question: str) -> dict:
        if self._retriever is None:
            raise ValueError("QA 链未初始化，请先调用 build_qa_chain()")
        
        print(f"\n原始问题：{question}")
        
        search_query = question
        if self.use_query_rewrite and self.query_rewriter:
            print("\n[查询改写] 正在优化查询...")
            search_query = self.query_rewriter.rewrite(question)
            print(f"[查询改写] 使用改写后的查询进行检索")
        
        source_docs = []
        
        if self.use_structured and self.structured_store:
            print("使用联合检索 (向量 + 结构化)...")
            
            structured_results = self.structured_store.query_by_keywords(search_query, limit=config.SEARCH_K)
            
            for result in structured_results:
                content_parts = []
                for key, value in result['row_data'].items():
                    if value:
                        content_parts.append(f"{key}: {value}")
                content = "，".join(content_parts)
                
                metadata = {
                    'source': result['source'],
                    'doc_type': '表格数据',
                    'data_type': result['data_type'],
                    'sheet_name': result.get('sheet_name'),
                    'row_index': result.get('row_index'),
                }
                
                doc = Document(page_content=content, metadata=metadata)
                source_docs.append(doc)
        
        vector_docs = self._retriever.invoke(search_query)
        source_docs.extend(vector_docs)
        
        source_docs = source_docs[:config.SEARCH_K * 2]
        
        context_parts = []
        for i, doc in enumerate(source_docs, 1):
            source_label = self._format_source(doc)
            context_parts.append(f"【来源 {i}】{source_label}\n{doc.page_content}")
        
        context = "\n\n".join(context_parts)
        
        graph_context = ""
        if self.use_graph and self.knowledge_graph:
            print("使用知识图谱增强检索...")
            graph_context = self._get_graph_context(search_query)
        
        if graph_context:
            prompt = PromptTemplate(
                template=GRAPH_RAG_PROMPT,
                input_variables=["context", "question", "graph_context"]
            )
            chain = prompt | self.llm | StrOutputParser()
            answer = chain.invoke({
                "context": context,
                "question": question,
                "graph_context": graph_context
            })
        else:
            prompt = PromptTemplate(
                template=VETERANS_AFFAIRS_PROMPT,
                input_variables=["context", "question"]
            )
            chain = prompt | self.llm | StrOutputParser()
            answer = chain.invoke({"context": context, "question": question})
        
        sources = [self._format_source(doc) for doc in source_docs]
        chunk_ids = [doc.metadata.get('chunk_id', f'chunk_{i}') for i, doc in enumerate(source_docs)]
        
        print(f"\n回答：{answer}")
        print(f"\n参考文档数量：{len(source_docs)}")
        
        return {
            "question": question,
            "rewritten_query": search_query if self.use_query_rewrite else None,
            "answer": answer,
            "source_documents": source_docs,
            "sources": sources,
            "chunk_ids": chunk_ids,
            "graph_context": graph_context if self.use_graph else None
        }
    
    def add_documents_and_update(self, documents: list[Document]):
        self.vector_store_manager.add_documents(documents)
        self.build_qa_chain()

if __name__ == "__main__":
    print("Graph RAG 链需要 DashScope API Key")
    print("请设置环境变量 DASHSCOPE_API_KEY 后再运行")
