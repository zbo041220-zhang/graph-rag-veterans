import sys
sys.path.append("..")

import re
from typing import List, Literal
from langchain_core.documents import Document

DocCategory = Literal[
    "政策法规",
    "办事指南", 
    "表格下载",
    "常见问题",
    "档案管理",
    "福利待遇",
    "其他"
]

CATEGORY_KEYWORDS = {
    "政策法规": [
        "条例", "规定", "办法", "通知", "意见", "决定", "令",
        "法律", "法规", "政策", "制度", "标准", "规范"
    ],
    "办事指南": [
        "流程", "步骤", "办理", "申请", "手续", "程序",
        "指南", "须知", "要求", "材料", "条件"
    ],
    "表格下载": [
        "表格", "表", "申请表", "登记表", "审批表",
        "填写", "下载", "样本", "模板"
    ],
    "常见问题": [
        "问题", "疑问", "解答", "咨询", "FAQ",
        "常见", "如何", "怎么", "能否", "是否"
    ],
    "档案管理": [
        "档案", "记录", "资料", "信息", "数据",
        "存储", "归档", "查询", "保管"
    ],
    "福利待遇": [
        "福利", "待遇", "补贴", "补助", "抚恤",
        "优待", "保障", "医疗", "就业", "教育"
    ]
}

def classify_document(content: str, filename: str = "") -> DocCategory:
    content_lower = content.lower()
    filename_lower = filename.lower()
    
    scores = {category: 0 for category in CATEGORY_KEYWORDS.keys()}
    
    for category, keywords in CATEGORY_KEYWORDS.items():
        for keyword in keywords:
            if keyword in content_lower:
                scores[category] += 2
            if keyword in filename_lower:
                scores[category] += 3
    
    if "表格" in filename_lower or "申请表" in filename_lower:
        scores["表格下载"] += 10
    
    if "政策" in filename_lower or "条例" in filename_lower:
        scores["政策法规"] += 10
    
    if "指南" in filename_lower or "流程" in filename_lower:
        scores["办事指南"] += 10
    
    max_score = max(scores.values())
    if max_score == 0:
        return "其他"
    
    for category, score in scores.items():
        if score == max_score:
            return category
    
    return "其他"

def classify_documents(documents: List[Document]) -> List[Document]:
    for doc in documents:
        source = doc.metadata.get('source', '')
        content = doc.page_content
        category = classify_document(content, source)
        doc.metadata['doc_category'] = category
    
    return documents

def get_category_description(category: DocCategory) -> str:
    descriptions = {
        "政策法规": "国家和地方关于退伍军人事务的法律法规、政策文件",
        "办事指南": "退伍军人办理各项事务的流程、步骤和须知",
        "表格下载": "各类申请表、登记表等表格文件",
        "常见问题": "退伍军人常见问题解答",
        "档案管理": "退伍军人档案信息管理相关内容",
        "福利待遇": "退伍军人福利待遇、补贴补助相关政策",
        "其他": "其他相关文档"
    }
    return descriptions.get(category, "未知分类")

if __name__ == "__main__":
    test_docs = [
        "根据《退伍军人保障法》规定，退伍军人享有以下权益...",
        "申请退伍军人优待证需要准备以下材料：身份证、退伍证...",
        "退伍军人优待证申请表\n姓名：____\n身份证号：____",
        "常见问题：退伍军人如何办理优待证？"
    ]
    
    for doc in test_docs:
        category = classify_document(doc)
        print(f"分类：{category}")
        print(f"内容：{doc[:50]}...")
        print()
