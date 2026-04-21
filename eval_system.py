# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, 'D:/Trae_project/rag_document_system')

import openai
import pandas as pd
from tqdm import tqdm
from main import RAGDocumentSystem
from config import config
from src.rag_chain import RAGChain
from src.graph_rag_chain import GraphRAGChain
import json
import os
from pathlib import Path


def load_api_key():
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    if not api_key:
        env_file = Path("D:/Trae_project/rag_document_system/.env")
        if env_file.exists():
            with open(env_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('DASHSCOPE_API_KEY='):
                        api_key = line.split('=', 1)[1].strip().strip('"').strip("'")
                        break
    return api_key


class RAGABEvaluator:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or load_api_key() or config.DASHSCOPE_API_KEY
        
        if not self.api_key:
            raise ValueError("请提供 DashScope API Key! 设置环境变量或在 .env 文件中配置")
        
        os.environ["DASHSCOPE_API_KEY"] = self.api_key
        
        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        
        self.system_with_rerank = None
        self.system_no_rerank = None
    
    def _init_systems(self):
        print("初始化系统（无 Reranker）...")
        self.system_no_rerank = RAGDocumentSystem(
            api_key=self.api_key,
            use_graph=True
        )
        self.system_no_rerank.load_existing_index()
        
        from src.graph_rag_chain import GraphRAGChain
        temp_chain = GraphRAGChain(
            api_key=self.api_key,
            use_structured=True,
            use_graph=True
        )
        temp_chain.build_qa_chain(self.system_no_rerank.vector_store_manager.vector_store)
        self.system_no_rerank.rag_chain = temp_chain
        
        print("初始化系统（有 Reranker）...")
        self.system_with_rerank = RAGDocumentSystem(
            api_key=self.api_key,
            use_graph=True
        )
        self.system_with_rerank.load_existing_index()
        self.system_with_rerank.initialize_rag()
    
    def run_query(self, question: str, use_reranker: bool = True) -> dict:
        if use_reranker:
            result = self.system_with_rerank.query(question)
        else:
            result = self.system_no_rerank.query(question)
        
        context_chunks = []
        for i, doc in enumerate(result.get('source_documents', [])):
            chunk_info = {
                "chunk_id": result.get('chunk_ids', [])[i] if i < len(result.get('chunk_ids', [])) else f"chunk_{i}",
                "content": doc.page_content,
                "source": doc.metadata.get('source', ''),
                "doc_category": doc.metadata.get('doc_category', ''),
            }
            context_chunks.append(chunk_info)
        
        return {
            "question": question,
            "answer": result.get("answer", ""),
            "context": "\n\n".join([c['content'] for c in context_chunks]),
            "context_chunks": context_chunks,
            "use_reranker": use_reranker
        }
    
    def evaluate_faithfulness(self, question: str, answer: str, context: str) -> float:
        prompt = f"""你是一个严格的评测员。
用户问题：{question}
检索上下文：{context}
模型答案：{answer}

请执行以下步骤：
1. 将模型答案拆解为多个独立的原子陈述。
2. 针对每个陈述，判断它是否**仅能**从检索上下文中推导出来（输出 True 或 False）。
3. 最后只输出一个浮点数得分，格式如：Score: 0.85（计算方式：True的数量/总陈述数量）。
"""
        
        try:
            response = self.client.chat.completions.create(
                model="qwen-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            
            content = response.choices[0].message.content
            
            score_str = content.split("Score:")[1].strip() if "Score:" in content else ""
            
            score_str = ''.join(c for c in score_str if c.isdigit() or c == '.')
            
            if score_str:
                return float(score_str[:4])
            return 0.0
        except Exception as e:
            print(f"忠实度评估失败: {e}")
            return 0.0
    
    def evaluate_hit_rate(self, ground_truth_chunks: list, retrieved_chunks: list) -> float:
        gt_set = set(ground_truth_chunks)
        retrieved_set = set([c['chunk_id'] for c in retrieved_chunks])
        
        hits = len(gt_set & retrieved_set)
        return hits / len(gt_set) if gt_set else 0.0
    
    def evaluate_mrr(self, ground_truth_chunks: list, retrieved_chunks: list) -> float:
        for i, chunk in enumerate(retrieved_chunks, 1):
            if chunk['chunk_id'] in ground_truth_chunks:
                return 1.0 / i
        return 0.0
    
    def evaluate_chunk_rank(self, ground_truth_chunks: list, retrieved_chunks: list) -> int:
        for i, chunk in enumerate(retrieved_chunks, 1):
            if chunk['chunk_id'] in ground_truth_chunks:
                return i
        return -1


def create_eval_folder():
    eval_dir = Path("D:/Trae_project/rag_document_system/evaluation")
    eval_dir.mkdir(exist_ok=True)
    
    template_data = {
        "question": ["示例问题1", "示例问题2"],
        "ground_truth_chunks": ["chunk_xxx_0; chunk_xxx_1", "chunk_yyy_0"],
        "expected_answer": ["标准答案1", "标准答案2"]
    }
    
    df = pd.DataFrame(template_data)
    template_path = eval_dir / "golden_dataset_template.xlsx"
    df.to_excel(template_path, index=False)
    
    print(f"\n已创建评测文件夹: {eval_dir}")
    print(f"模板文件: {template_path}")
    print("\n请将你的20个QA数据保存到该文件夹，命名为 golden_dataset_20.xlsx")
    print("格式要求:")
    print("  - question: 问题")
    print("  - ground_truth_chunks: 正确的chunk_id列表，用分号分隔")
    print("  - expected_answer: 标准答案（可选）")
    
    return str(eval_dir)


def run_ab_evaluation(dataset_path: str, api_key: str = None):
    df = pd.read_excel(dataset_path)
    
    col_question = None
    col_chunk_id = None
    col_type = None
    col_answer = None
    
    for col in df.columns:
        c = col.replace('\xa0', ' ').strip().lower()
        if 'question' in c and '用户' in c:
            col_question = col
        elif 'chunk_id' in c or ('chunk' in c and 'id' in c and '切分' in col):
            col_chunk_id = col
        elif 'type' in c and ('单跳' in col or '多跳' in col):
            col_type = col
        elif 'ground_truth' in c or 'context' in c:
            col_answer = col
    
    print(f"Detected columns:")
    print(f"  question: {repr(col_question)}")
    print(f"  chunk_id: {repr(col_chunk_id)}")
    print(f"  type: {repr(col_type)}")
    print(f"  answer: {repr(col_answer)}")
    
    evaluator = RAGABEvaluator(api_key=api_key)
    evaluator._init_systems()
    
    results = []
    
    print(f"\n{'='*60}")
    print(f"开始 A/B 评测")
    print(f"总问题数: {len(df)}")
    print(f"{'='*60}\n")
    
    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        q = str(row.get(col_question, '') or '').strip() if col_question else ''
        
        if not q or len(q) < 2:
            print(f"\n跳过空行 {index}")
            continue
        
        gt_chunks_raw = str(row.get(col_chunk_id, '') or '').strip() if col_chunk_id else ''
        
        gt_chunks = [c.strip() for c in gt_chunks_raw.split(';') if c.strip()]
        q_type = str(row.get(col_type, '') or '').strip() if col_type else 'factual'
        expected_answer = str(row.get(col_answer, '') or '').strip() if col_answer else ''
        
        try:
            res_a = evaluator.run_query(q, use_reranker=False)
            res_b = evaluator.run_query(q, use_reranker=True)
            
            faith_a = evaluator.evaluate_faithfulness(q, res_a['answer'], res_a['context'])
            faith_b = evaluator.evaluate_faithfulness(q, res_b['answer'], res_b['context'])
            
            hit_rate_a = evaluator.evaluate_hit_rate(gt_chunks, res_a['context_chunks'])
            hit_rate_b = evaluator.evaluate_hit_rate(gt_chunks, res_b['context_chunks'])
            
            mmr_a = evaluator.evaluate_mrr(gt_chunks, res_a['context_chunks'])
            mmr_b = evaluator.evaluate_mrr(gt_chunks, res_b['context_chunks'])
            
            rank_a = evaluator.evaluate_chunk_rank(gt_chunks, res_a['context_chunks'])
            rank_b = evaluator.evaluate_chunk_rank(gt_chunks, res_b['context_chunks'])
            
            results.append({
                "index": index,
                "question": q,
                
                "faith_no_rerank": faith_a,
                "faith_with_rerank": faith_b,
                
                "hit_rate_no_rerank": hit_rate_a,
                "hit_rate_with_rerank": hit_rate_b,
                
                "mmr_no_rerank": mmr_a,
                "mmr_with_rerank": mmr_b,
                
                "rank_no_rerank": rank_a,
                "rank_with_rerank": rank_b,
                
                "answer_no_rerank": res_a['answer'],
                "answer_with_rerank": res_b['answer'],
                
                "chunks_no_rerank": [c['chunk_id'] for c in res_a['context_chunks']],
                "chunks_with_rerank": [c['chunk_id'] for c in res_b['context_chunks']],
                
                "ground_truth_chunks": gt_chunks,
            })
            
        except Exception as e:
            print(f"\n问题 {index} 处理失败: {e}")
            results.append({
                "index": index,
                "question": q,
                "faith_no_rerank": 0.0,
                "faith_with_rerank": 0.0,
                "hit_rate_no_rerank": 0.0,
                "hit_rate_with_rerank": 0.0,
                "mmr_no_rerank": 0.0,
                "mmr_with_rerank": 0.0,
                "rank_no_rerank": -1,
                "rank_with_rerank": -1,
                "answer_no_rerank": f"ERROR: {str(e)}",
                "answer_with_rerank": f"ERROR: {str(e)}",
                "chunks_no_rerank": [],
                "chunks_with_rerank": [],
                "ground_truth_chunks": gt_chunks,
            })
    
    results_df = pd.DataFrame(results)
    
    def clean_emoji(text):
        if not isinstance(text, str):
            return text
        import re
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s\.,;:!?()（）。，；：！？《》""''【】\-\+\*/=<>@#$%^&~`|\\/\n\r\t]', '', text)
        return text.strip()
    
    for col in results_df.columns:
        if results_df[col].dtype == 'object':
            results_df[col] = results_df[col].apply(clean_emoji)
    
    eval_dir = Path(dataset_path).parent
    output_excel = eval_dir / "ab_evaluation_results.xlsx"
    output_json = eval_dir / "ab_evaluation_detailed.json"
    
    try:
        results_df.to_excel(output_excel, index=False, engine='openpyxl')
        print(f"\n结果已保存到: {output_excel}")
    except PermissionError:
        import time
        timestamp = int(time.time())
        output_excel_alt = eval_dir / f"ab_evaluation_results_{timestamp}.xlsx"
        results_df.to_excel(output_excel_alt, index=False, engine='openpyxl')
        print(f"\n[警告] 原结果文件被占用，已保存到: {output_excel_alt}")
        print("提示：请关闭 Excel 后可重命名文件")
        output_excel = output_excel_alt
    
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    
    print(f"\n{'='*60}")
    print("====== A/B 评测结果 ======")
    print("=" * 60)
    
    print("\n【无 Reranker】")
    print(f"  平均忠实度:     {results_df['faith_no_rerank'].mean():.3f}")
    print(f"  平均命中率:     {results_df['hit_rate_no_rerank'].mean():.3f}")
    print(f"  平均 MRR:       {results_df['mmr_no_rerank'].mean():.3f}")
    print(f"  正确 Chunk 排名: {results_df[results_df['rank_no_rerank'] > 0]['rank_no_rerank'].mean():.1f} (命中时)")
    
    print("\n【有 Reranker】")
    print(f"  平均忠实度:     {results_df['faith_with_rerank'].mean():.3f}")
    print(f"  平均命中率:     {results_df['hit_rate_with_rerank'].mean():.3f}")
    print(f"  平均 MRR:       {results_df['mmr_with_rerank'].mean():.3f}")
    print(f"  正确 Chunk 排名: {results_df[results_df['rank_with_rerank'] > 0]['rank_with_rerank'].mean():.1f} (命中时)")
    
    print("-" * 60)
    
    faith_improve = (results_df['faith_with_rerank'].mean() - results_df['faith_no_rerank'].mean())
    hit_improve = (results_df['hit_rate_with_rerank'].mean() - results_df['hit_rate_no_rerank'].mean())
    mmr_improve = (results_df['mmr_with_rerank'].mean() - results_df['mmr_no_rerank'].mean())
    
    print("\n【提升幅度 (有 Reranker - 无 Reranker)】")
    print(f"  忠实度提升:   {faith_improve:+.3f}")
    print(f"  命中率提升:   {hit_improve:+.3f}")
    print(f"  MRR 提升:     {mmr_improve:+.3f}")
    
    print("=" * 60)
    print(f"\n结果已保存:")
    print(f"  Excel: {output_excel}")
    print(f"  JSON:  {output_json}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Graph RAG A/B 评测工具")
    parser.add_argument("--dataset", type=str, help="黄金数据集路径")
    parser.add_argument("--create-folder", action="store_true", help="创建评测文件夹和模板")
    parser.add_argument("--api-key", type=str, help="DashScope API Key")
    
    args = parser.parse_args()
    
    if args.create_folder:
        create_eval_folder()
    elif args.dataset and os.path.exists(args.dataset):
        run_ab_evaluation(args.dataset, args.api_key)
    else:
        print("参数错误！使用方法:")
        print("  1. 创建评测文件夹: python eval_system.py --create-folder")
        print("  2. 运行评测:       python eval_system.py --dataset evaluation/golden_dataset_20.xlsx")
