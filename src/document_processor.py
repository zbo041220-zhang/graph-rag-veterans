import sys
sys.path.append("..")

from config import config
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pathlib import Path
from typing import List, Literal
import os
import re
import hashlib

from .doc_classifier import classify_documents
from .doc_cleaner import RedHeaderDocCleaner

class StructureBasedTextSplitter:
    def __init__(self, max_chunk_size: int = 1000):
        self.max_chunk_size = max_chunk_size
        self.chunk_counter = 0
        
    def _generate_chunk_id(self, doc) -> str:
        source = doc.metadata.get('source', 'unknown')
        content_hash = hashlib.md5(doc.page_content[:200].encode()).hexdigest()[:8]
        chunk_id = f"chunk_{source}_{self.chunk_counter}_{content_hash}"
        self.chunk_counter += 1
        return chunk_id
        
    def split_by_structure(self, documents: List[Document]) -> List[Document]:
        split_docs = []
        
        for doc in documents:
            content = doc.page_content
            metadata = doc.metadata.copy()
            
            sections = self._extract_sections(content)
            
            for section_title, section_content in sections:
                if not section_content.strip():
                    continue
                
                new_metadata = metadata.copy()
                new_metadata['section_title'] = section_title
                
                if len(section_content) > self.max_chunk_size:
                    sub_chunks = self._split_large_section(section_content)
                    for i, chunk in enumerate(sub_chunks):
                        chunk_metadata = new_metadata.copy()
                        chunk_metadata['chunk_index'] = i
                        temp_doc = Document(page_content=chunk, metadata=chunk_metadata)
                        chunk_metadata['chunk_id'] = self._generate_chunk_id(temp_doc)
                        split_docs.append(Document(
                            page_content=chunk,
                            metadata=chunk_metadata
                        ))
                else:
                    temp_doc = Document(page_content=section_content, metadata=new_metadata)
                    new_metadata['chunk_id'] = self._generate_chunk_id(temp_doc)
                    split_docs.append(Document(
                        page_content=section_content,
                        metadata=new_metadata
                    ))
        
        return split_docs
    
    def _extract_sections(self, content: str) -> List[tuple]:
        sections = []
        
        patterns = [
            (r'^第[一二三四五六七八九十]+[章节条]\s*(.+)$', True),
            (r'^[一二三四五六七八九十]+[、.]\s*(.+)$', True),
            (r'^\d+[、.]\s*(.+)$', True),
            (r'^\([一二三四五六七八九十]+\)\s*(.+)$', True),
            (r'^\(\d+\)\s*(.+)$', True),
            (r'^【(.+)】', True),
            (r'^#+\s*(.+)$', True),
        ]
        
        lines = content.split('\n')
        current_section = ""
        current_title = "正文"
        
        for line in lines:
            is_header = False
            for pattern, has_group in patterns:
                match = re.match(pattern, line.strip())
                if match:
                    if current_section.strip():
                        sections.append((current_title, current_section.strip()))
                    
                    if has_group and match.lastindex >= 1:
                        try:
                            current_title = match.group(1)
                        except IndexError:
                            current_title = line.strip()
                    else:
                        current_title = line.strip()
                    
                    current_section = line + "\n"
                    is_header = True
                    break
            
            if not is_header:
                current_section += line + "\n"
        
        if current_section.strip():
            sections.append((current_title, current_section.strip()))
        
        return sections if sections else [("正文", content)]
    
    def _split_large_section(self, content: str) -> List[str]:
        chunks = []
        paragraphs = content.split('\n\n')
        current_chunk = ""
        
        for para in paragraphs:
            if len(current_chunk) + len(para) + 2 <= self.max_chunk_size:
                current_chunk += para + "\n\n"
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = para + "\n\n"
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks if chunks else [content]


class DocumentProcessor:
    def __init__(
        self,
        chunk_method: Literal["character", "semantic", "structure"] = "structure",
        chunk_size: int = None,
        chunk_overlap: int = None,
        semantic_breakpoint_type: str = "percentile",
        enable_cleaning: bool = True
    ):
        self.chunk_method = chunk_method
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
        self.semantic_breakpoint_type = semantic_breakpoint_type
        self.enable_cleaning = enable_cleaning
        
        if enable_cleaning:
            print("启用红头文件清洗...")
            self.cleaner = RedHeaderDocCleaner()
        
        if chunk_method == "semantic":
            print("使用语义切分模式...")
            from .embeddings import get_embeddings
            from langchain_experimental.text_splitter import SemanticChunker
            embeddings = get_embeddings()
            self.text_splitter = SemanticChunker(
                embeddings=embeddings,
                breakpoint_threshold_type=semantic_breakpoint_type,
                breakpoint_threshold_amount=None,
                number_of_chunks=None
            )
        elif chunk_method == "structure":
            print("使用结构化切分模式...")
            self.text_splitter = StructureBasedTextSplitter(
                max_chunk_size=self.chunk_size
            )
        else:
            print(f"使用字符切分模式，块大小：{self.chunk_size}, 重叠：{self.chunk_overlap}")
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
            )
        
    def load_document(self, file_path: str) -> List[Document]:
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        print(f"正在加载文档：{file_path}")
        
        if suffix == ".pdf":
            loader = PyPDFLoader(file_path)
        elif suffix == ".txt":
            loader = TextLoader(file_path, encoding="utf-8")
        elif suffix == ".docx":
            loader = Docx2txtLoader(file_path)
        elif suffix in [".xlsx", ".xls"]:
            loader = UnstructuredExcelLoader(file_path)
        else:
            raise ValueError(f"不支持的文件格式：{suffix}")
        
        documents = loader.load()
        print(f"文档加载成功，共 {len(documents)} 页/段")
        return documents
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        if self.enable_cleaning and hasattr(self, 'cleaner'):
            print("正在进行红头文件清洗...")
            documents = self.cleaner.clean_documents(documents)
        
        if self.chunk_method == "semantic":
            print(f"正在进行语义切分 (breakpoint_type: {self.semantic_breakpoint_type})...")
            split_docs = self.text_splitter.split_documents(documents)
        elif self.chunk_method == "structure":
            print("正在进行结构化切分...")
            split_docs = self.text_splitter.split_by_structure(documents)
        else:
            print(f"正在分割文档，块大小：{self.chunk_size}, 重叠：{self.chunk_overlap}")
            split_docs = self.text_splitter.split_documents(documents)
        
        split_docs = classify_documents(split_docs)
        
        print(f"文档分割完成，共 {len(split_docs)} 个文本块")
        return split_docs
    
    def process_document(self, file_path: str) -> List[Document]:
        documents = self.load_document(file_path)
        split_docs = self.split_documents(documents)
        return split_docs
    
    def process_directory(self, directory: str = None) -> List[Document]:
        dir_path = Path(directory or config.DOCUMENTS_DIR)
        
        if not dir_path.exists():
            print(f"目录不存在，已创建：{dir_path}")
            os.makedirs(dir_path, exist_ok=True)
            return []
        
        all_documents = []
        supported_extensions = [".pdf", ".txt", ".docx", ".xlsx", ".xls"]
        
        for file_path in dir_path.rglob("*"):
            if file_path.suffix.lower() in supported_extensions:
                try:
                    docs = self.process_document(str(file_path))
                    all_documents.extend(docs)
                except Exception as e:
                    print(f"处理文件 {file_path} 失败：{e}")
        
        print(f"目录处理完成，共 {len(all_documents)} 个文本块")
        return all_documents

if __name__ == "__main__":
    processor = DocumentProcessor(chunk_method="structure")
    
    test_doc = Document(
        page_content="""第一章 总则

第一条 为了保障退伍军人的合法权益，制定本条例。

第二条 本条例适用于所有退伍军人。

第二章 福利待遇

第三条 退伍军人享有以下福利：
1. 医疗保障
2. 就业优先
3. 教育优待""",
        metadata={"source": "test.txt"}
    )
    split_docs = processor.split_documents([test_doc])
    print(f"分割后文档数：{len(split_docs)}")
    for i, doc in enumerate(split_docs):
        print(f"\n块 {i+1}:")
        print(f"  标题：{doc.metadata.get('section_title', '无')}")
        print(f"  分类：{doc.metadata.get('doc_category', '无')}")
        print(f"  内容：{doc.page_content[:100]}...")
