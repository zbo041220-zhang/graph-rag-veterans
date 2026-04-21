<p align="center">
  <h1>🏛️ Graph RAG - 退伍军人事务政策智能问答系统</h1>
  <p>基于知识图谱增强的检索生成系统 (Graph RAG) for Veterans Affairs Bureau Policy Q&A</p>

  <p>
    <a href="#features">特性</a> •
    <a href="#quick-start">快速开始</a> •
    <a href="#api-docs">API文档</a> •
    <a href="#evaluation">评测系统</a> •
    <a href="#architecture">架构设计</a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" />
    <img src="https://img.shields.io/badge/LangChain-0.1-green.svg" />
    <img src="https://img.shields.io/badge/FastAPI-0.109-red.svg" />
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" />
  </p>
</p>

---

## 📖 简介

本项目是一个**生产级 Graph RAG（知识图谱增强的检索生成）系统**，专门针对**退伍军人事务管理局政策文件**进行智能问答。系统融合了向量检索、知识图谱推理、结构化数据查询和重排序技术，为政务文档管理提供精准的政策咨询服务。

### 🎯 核心能力

| 能力 | 技术方案 | 说明 |
|------|---------|------|
| **语义检索** | FAISS + BGE-large-zh-v1.5 | 高质量中文向量嵌入 |
| **关键词检索** | BM25 + Jieba 分词 | 精确匹配专有名词 |
| **图谱推理** | JSON Knowledge Graph + DFS | 多跳关系推理 |
| **混合检索** | Vector + BM25 Fusion | 召回率与精度平衡 |
| **智能重排** | Cross-Encoder Reranker | 结果精排序 |
| **文档清洗** | 正则表达式 | 红头文件自动清洗 |
| **结构化切分** | 基于章节标题 | 智能文档分块 |

---

## ✨ Features

- 🔍 **Hybrid Retrieval**: 向量语义搜索 + BM25关键词搜索双路召回
- 🕸️ **Knowledge Graph**: DFS多跳推理，支持复杂关联问题
- 📊 **Structured Data**: 自动提取表格/表单数据，SQLite存储
- 🧹 **Document Cleaning**: 中文红头文件自动清洗（去除文号、页码、页眉页脚）
- 📝 **Structure Splitting**: 按章节/条款智能切分，保留文档结构
- 🔄 **Query Rewriting**: 多查询扩展，提升召回率
- 📈 **A/B Evaluation**: 内置评测框架，支持忠实度/命中率/MRR/排名四大指标
- 🌐 **REST API**: FastAPI 接口，支持 Swagger 文档
- 💻 **Web UI**: Streamlit 可视化界面

---

## 🚀 Quick Start

### 环境要求

- Python 3.10+
- DashScope API Key（阿里云千问模型）

### 1. 安装依赖

```bash
git clone https://github.com/your-username/graph-rag-veterans.git
cd graph-rag-veterans

python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

pip install -r requirements.txt
```

### 2. 配置 API Key

**方式一：环境变量（推荐）**

```bash
# Windows
set DASHSCOPE_API_KEY=your-api-key-here

# Linux/Mac
export DASHSCOPE_API_KEY='your-api-key-here'
```

**方式二：.env 文件**

```bash
echo "DASHSCOPE_API_KEY=your-api-key-here" > .env
```

> 获取 API Key: https://dashscope.console.aliyun.com/

### 3. 摄入文档

将政策文件放入 `documents/` 目录后运行：

```bash
python main.py --ingest ./documents
```

支持的文档格式：`PDF`, `DOCX`, `XLSX`, `TXT`

### 4. 开始问答

**交互模式：**
```bash
python main.py
```

**单次查询：**
```bash
python main.py --query "光荣院最低要设置多少张床位？"
```

**启动 API 服务：**
```bash
python api_server.py
# 访问 http://127.0.0.1:8000/docs 查看 API 文档
```

---

## 🌐 API Docs

启动 API 服务器后访问：

- **Swagger UI**: http://127.0.0.1:8000/docs
- **ReDoc**: http://127.0.0.1:8000/redoc

### 主要接口

#### POST `/api/query` - 政策问答

```bash
curl -X POST "http://localhost:8000/api/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "光荣院里服务对象的居住用房每间最小多少平方米？",
    "use_reranker": true,
    "use_graph": true,
    "top_k": 5
  }'
```

**响应示例：**
```json
{
  "answer": "根据《光荣院管理办法》第二十七条规定，服务对象居住用房每间应当不小于15平方米...",
  "chunk_ids": ["chunk_...光荣院管理办法.pdf_91_ff13bcbb"],
  "sources": [...],
  "metadata": {
    "model": "qwen-plus",
    "latency_ms": 1234
  }
}
```

#### POST `/api/ingest` - 文档入库

```bash
curl -X POST "http://localhost:8000/api/ingest" \
  -H "Content-Type: application/json" \
  -d '{"file_path": "./documents/new_policy.pdf", "build_graph": true}'
```

#### GET `/api/status` - 系统状态

```bash
curl http://localhost:8000/api/status
```

完整接口文档请查看 [api_server.py](api_server.py) 或访问在线 Swagger。

---

## 📊 Evaluation System

内置 A/B 测试框架，对比有/无 Reranker 的效果。

### 运行评测

```bash
python eval_system.py --dataset ./evaluation/golden_dataset.xlsx
```

### 评测指标

| 指标 | 说明 | 范围 |
|------|------|------|
| **Faithfulness** | 答案是否基于检索上下文 | 0~1 |
| **Hit Rate** | 正确 chunk 命中率 | 0~1 |
| **MRR** | 平均倒数排名 | 0~1 |
| **Chunk Rank** | 正确 chunk 的位置 | 1~N |

### 黄金数据集格式

`evaluation/golden_dataset.xlsx`:

| 列名 | 说明 |
|------|------|
| question (用户问题) | 测试问题 |
| true_chunk_id (切分文档ID) | 正确的 chunk ID（分号分隔多个）|
| type (单跳还是多跳) | factual / multi_hop |

导出所有 chunk ID：
```bash
python export_chunks.py
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        用户查询                              │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                    Query Rewriter                            │
│                 （多查询扩展）                                │
└──────────────────────────┬──────────────────────────────────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
       ┌──────────┐  ┌──────────┐  ┌──────────┐
       │  Vector  │  │   BM25   │  │ Knowledge│
       │  Search  │  │ Keyword  │  │  Graph   │
       │  (FAISS) │  │  Search  │  │  (DFS)   │
       └────┬─────┘  └────┬─────┘  └────┬─────┘
            │             │             │
            └─────────────┼─────────────┘
                          ▼
                  ┌──────────────┐
                  │   Fusion &   │
                  │  Reranking   │
                  └──────┬───────┘
                         ▼
                  ┌──────────────┐
                  │   LLM (Qwen) │
                  │  Answer Gen  │
                  └──────────────┘
```

## 📁 Project Structure

```
graph-rag-veterans/
├── api_server.py              # FastAPI REST API 服务
├── main.py                    # CLI 入口
├── eval_system.py             # A/B 评测框架
├── export_chunks.py           # 导出 Chunk ID
│
├── config/
│   └── config.py              # 配置文件
│
├── src/
│   ├── embeddings.py          # BGE 嵌入模型
│   ├── vectorstore.py         # FAISS 向量库
│   ├── document_processor.py  # 文档处理 & 结构化切分
│   ├── doc_cleaner.py         # 红头文件清洗
│   ├── doc_classifier.py      # 文档分类
│   ├── graph_rag_chain.py     # Graph RAG 链
│   ├── rag_chain.py           # 基础 RAG 链
│   ├── reranker.py            # 重排序器
│   ├── hybrid_retriever.py    # 混合检索
│   ├── bm25_retriever.py      # BM25 检索
│   ├── query_rewriter.py      # 查询改写
│   ├── knowledge_graph.py     # 知识图谱 (DFS)
│   ├── structured_parser.py   # 结构化解析
│   └── structured_store.py    # 结构化存储
│
├── documents/                 # 示例文档
├── vector_db/                 # 向量数据库 (gitignore)
├── evaluation/                # 评测工具
│
├── .trae/skills/              # Agent Skill 定义
├── .gitignore
├── requirements.txt
├── README.md
└── LICENSE                   # MIT License
```

## ⚙️ Configuration

编辑 `config/config.py`：

```python
# LLM 配置
LLM_MODEL = "qwen-plus"
LLM_TEMPERATURE = 0.3          # 低温度保证事实准确性

# 检索配置
SEARCH_K = 5                    # 检索返回数量
RERANK_TOP_K = 5                # 重排序后数量
ENABLE_STRUCTURED_SEARCH = True # 启用结构化搜索

# 嵌入模型
EMBEDDING_MODEL = "BAAI/bge-large-zh-v1.5"

# 切分配置
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
```

## 🛠️ Tech Stack

| 组件 | 技术 |
|------|------|
| LLM | 阿里云通义千问 (Qwen Plus) via DashScope |
| Embedding | BAAI/bge-large-zh-v1.5 |
| Vector DB | FAISS |
| Knowledge Graph | JSON + DFS Traversal |
| Structured Data | SQLite |
| Web Framework | FastAPI + Streamlit |
| Reranker | Cross-Encoder |

## 📈 Benchmark Results

在 20 个退伍军人事务政策问题上测试：

| 指标 | 无 Reranker | 有 Reranker | 提升 |
|------|:-----------:|:-----------:|:----:|
| Faithfulness | 0.8805 | 0.8950 | +1.45% |
| Hit Rate | 0.9000 | 0.9000 | - |
| MRR | 0.9000 | 0.9000 | - |

> 注：由于测试文档量较少（5份），Reranker 提升有限。大规模文档场景下效果更明显。

## 📄 Sample Documents

项目包含 5 份真实退伍军人事务政策文件作为示例：

1. 《光荣院管理办法》
2. 《军队离休退休干部服务管理办法》
3. 《军队无军籍退休职工管理办法》
4. 《烈士安葬办法》
5. 《伤残抚恤管理办法》

## 🔒 Security Notes

- ⚠️ `.env` 文件包含 API Key，已加入 `.gitignore`
- ⚠️ `vector_db/` 目录包含索引文件，已加入 `.gitignore`
- 请勿将包含敏感信息的配置提交到公开仓库

## 🤝 Contributing

欢迎贡献！请遵循以下步骤：

1. Fork 本仓库
2. 创建功能分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 开启 Pull Request

## 📜 License

本项目采用 [MIT License](LICENSE) 开源。

## 🙏 Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) - LLM 应用开发框架
- [FAISS](https://github.com/facebookresearch/faiss) - Facebook AI 相似性搜索
- [BGE Embeddings](https://huggingface.co/BAAI/bge-large-zh-v1.5) - BAAI 中文嵌入模型
- [DashScope](https://dashscope.console.aliyun.com/) - 阿里云大模型服务平台

---

<p align="center">
  Made with ❤️ for 退伍军人事务管理局
</p>
