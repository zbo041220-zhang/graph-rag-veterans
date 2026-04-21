import sys
sys.path.append("..")

from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from config import config

class QueryRewriter:
    """
    查询改写器：优化用户问题，使其更适合检索
    
    功能：
    - 澄清模糊问题
    - 补充关键信息
    - 规范化表述
    - 扩展同义词
    """
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.DASHSCOPE_API_KEY
        self.llm = ChatOpenAI(
            model_name=config.QWEN_MODEL_NAME,
            openai_api_key=self.api_key,
            openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=0.1,
        )
    
    def rewrite(self, original_query: str) -> str:
        """
        改写用户查询，使其更清晰、更适合检索
        
        Args:
            original_query: 原始用户问题
            
        Returns:
            改写后的查询
        """
        prompt_template = PromptTemplate(
            input_variables=["query"],
            template="""你是一个查询优化专家。请优化以下用户查询，使其更适合文档检索系统。

原始查询：{query}

请按照以下原则优化查询：
1. 澄清模糊表述：将代词（它、这个、那个）替换为具体名词
2. 补充关键信息：根据上下文补充必要的背景信息
3. 规范化表述：使用标准、专业的术语
4. 扩展关键词：添加相关的同义词或近义词（用括号标注）
5. 保持简洁：不要过度扩展，保持查询的可理解性

注意：
- 如果原始查询已经很清晰，可以直接返回原查询
- 不要改变查询的核心意图
- 只输出优化后的查询，不要解释

优化后的查询："""
        )
        
        chain = prompt_template | self.llm
        response = chain.invoke({"query": original_query})
        
        rewritten_query = response.content.strip()
        
        print(f"[Query Rewrite]")
        print(f"  原始: {original_query}")
        print(f"  改写: {rewritten_query}")
        
        return rewritten_query


class QueryRewriterWithCache:
    """带缓存的查询改写器"""
    
    def __init__(self, api_key: str = None):
        self.rewriter = QueryRewriter(api_key)
        self.cache = {}
    
    def rewrite(self, query: str, use_cache: bool = True) -> str:
        if use_cache and query in self.cache:
            print(f"[Cache] 使用缓存的查询改写结果")
            return self.cache[query]
        
        result = self.rewriter.rewrite(query)
        
        if use_cache:
            self.cache[query] = result
        
        return result
    
    def clear_cache(self):
        self.cache.clear()
        print("[Cache] 查询改写缓存已清空")


if __name__ == "__main__":
    import os
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    
    if not api_key:
        print("请设置 DASHSCOPE_API_KEY 环境变量")
        exit(1)
    
    rewriter = QueryRewriter(api_key)
    
    test_queries = [
        "什么是机器学习？",
        "它有哪些应用？",
        "怎么用这个技术？",
        "RAG系统的原理是什么？",
    ]
    
    print("=" * 60)
    print("查询改写测试")
    print("=" * 60)
    
    for query in test_queries:
        print(f"\n原始查询: {query}")
        rewritten = rewriter.rewrite(query)
        print(f"改写结果: {rewritten}")
        print("-" * 40)
