import sys
sys.path.append("..")

import json
import os
from typing import List, Dict, Set, Tuple
from pathlib import Path
from collections import defaultdict

from config import config
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

class KnowledgeGraph:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.DASHSCOPE_API_KEY
        self.graph_path = config.VECTOR_DB_DIR / "knowledge_graph.json"
        
        self.entities = {}
        self.relations = []
        self.entity_relations = defaultdict(list)
        
        self.llm = ChatOpenAI(
            model=config.QWEN_MODEL_NAME,
            api_key=self.api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=config.LLM_TEMPERATURE,
        )
        
        self._load_graph()
    
    def _load_graph(self):
        if self.graph_path.exists():
            try:
                with open(self.graph_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.entities = data.get('entities', {})
                    self.relations = data.get('relations', [])
                    
                    for rel in self.relations:
                        head = rel['head']
                        self.entity_relations[head].append(rel)
                
                print(f"知识图谱加载成功：{len(self.entities)} 个实体，{len(self.relations)} 条关系")
            except Exception as e:
                print(f"加载知识图谱失败：{e}")
    
    def _save_graph(self):
        os.makedirs(self.graph_path.parent, exist_ok=True)
        
        data = {
            'entities': self.entities,
            'relations': self.relations
        }
        
        with open(self.graph_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"知识图谱保存成功：{len(self.entities)} 个实体，{len(self.relations)} 条关系")
    
    def extract_triples(self, text: str, source: str = "") -> List[Dict]:
        prompt = PromptTemplate(
            template="""请从以下文本中提取实体和关系三元组。

文本：
{text}

要求：
1. 识别文本中的关键实体（如：政策名称、福利类型、办理事项、部门机构等）
2. 提取实体之间的关系，格式为：(头实体, 关系, 尾实体)
3. 每行输出一个三元组，格式：头实体|关系|尾实体

示例输出：
退伍军人保障法|规定|医疗保障
退伍军人|享有|就业优先权
优待证|需要|身份证

请输出三元组：""",
            input_variables=["text"]
        )
        
        chain = prompt | self.llm
        
        try:
            result = chain.invoke({"text": text[:1000]})
            content = result.content
            
            triples = []
            for line in content.strip().split('\n'):
                if '|' in line:
                    parts = line.split('|')
                    if len(parts) == 3:
                        head = parts[0].strip()
                        relation = parts[1].strip()
                        tail = parts[2].strip()
                        
                        if head and relation and tail:
                            triples.append({
                                'head': head,
                                'relation': relation,
                                'tail': tail,
                                'source': source
                            })
            
            return triples
        except Exception as e:
            print(f"提取三元组失败：{e}")
            return []
    
    def build_from_documents(self, documents: List[Document]):
        print("开始构建知识图谱...")
        
        all_triples = []
        
        for i, doc in enumerate(documents):
            if i % 10 == 0:
                print(f"处理进度：{i}/{len(documents)}")
            
            source = doc.metadata.get('source', '')
            triples = self.extract_triples(doc.page_content, source)
            all_triples.extend(triples)
        
        for triple in all_triples:
            head = triple['head']
            tail = triple['tail']
            
            if head not in self.entities:
                self.entities[head] = {
                    'name': head,
                    'count': 0,
                    'sources': set()
                }
            self.entities[head]['count'] += 1
            self.entities[head]['sources'].add(triple['source'])
            
            if tail not in self.entities:
                self.entities[tail] = {
                    'name': tail,
                    'count': 0,
                    'sources': set()
                }
            self.entities[tail]['count'] += 1
            self.entities[tail]['sources'].add(triple['source'])
        
        self.relations = all_triples
        
        for entity_name in self.entities:
            if isinstance(self.entities[entity_name]['sources'], set):
                self.entities[entity_name]['sources'] = list(self.entities[entity_name]['sources'])
        
        self._save_graph()
        print(f"知识图谱构建完成：{len(self.entities)} 个实体，{len(self.relations)} 条关系")
    
    def query_entity(self, entity_name: str, depth: int = 1) -> Dict:
        if entity_name not in self.entities:
            return {'entity': None, 'relations': []}
        
        related_relations = []
        visited = set()
        stack = [(entity_name, 0)]
        
        while stack:
            current_entity, current_depth = stack.pop()
            
            if current_entity in visited or current_depth > depth:
                continue
            
            visited.add(current_entity)
            
            for rel in self.entity_relations.get(current_entity, []):
                related_relations.append(rel)
                
                if current_depth < depth:
                    stack.append((rel['tail'], current_depth + 1))
        
        return {
            'entity': self.entities.get(entity_name),
            'relations': related_relations[:20]
        }
    
    def search_entities(self, query: str, top_k: int = 5) -> List[str]:
        matched_entities = []
        
        for entity_name, entity_info in self.entities.items():
            if query.lower() in entity_name.lower():
                matched_entities.append((entity_name, entity_info['count']))
        
        matched_entities.sort(key=lambda x: x[1], reverse=True)
        
        return [entity for entity, _ in matched_entities[:top_k]]
    
    def get_subgraph(self, entity_names: List[str], max_depth: int = 2) -> Dict:
        subgraph_entities = {}
        subgraph_relations = []
        
        for entity_name in entity_names:
            if entity_name in self.entities:
                subgraph_entities[entity_name] = self.entities[entity_name]
        
        for rel in self.relations:
            if rel['head'] in subgraph_entities or rel['tail'] in subgraph_entities:
                subgraph_relations.append(rel)
                
                if rel['head'] not in subgraph_entities:
                    subgraph_entities[rel['head']] = self.entities.get(rel['head'], {})
                if rel['tail'] not in subgraph_entities:
                    subgraph_entities[rel['tail']] = self.entities.get(rel['tail'], {})
        
        return {
            'entities': subgraph_entities,
            'relations': subgraph_relations[:50]
        }
    
    def get_statistics(self) -> Dict:
        return {
            'total_entities': len(self.entities),
            'total_relations': len(self.relations),
            'relation_types': len(set(rel['relation'] for rel in self.relations))
        }

if __name__ == "__main__":
    print("知识图谱模块")
    print("用于从文档中提取实体和关系，构建知识图谱")
