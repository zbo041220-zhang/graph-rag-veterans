# -*- coding: utf-8 -*-
import sys
sys.path.append("..")

import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from langchain_core.documents import Document
import json
import hashlib


class StructuredDocumentParser:
    def parse_excel(self, file_path: str) -> List[Document]:
        documents = []
        excel_file = pd.ExcelFile(file_path)
        
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            
            if df.empty:
                continue
            
            headers = df.columns.tolist()
            
            for idx, row in df.iterrows():
                row_dict = row.to_dict()
                
                content_parts = []
                for col in headers:
                    value = row_dict.get(col, '')
                    if pd.notna(value) and str(value).strip():
                        content_parts.append(f"{col}: {value}")
                
                content = "，".join(content_parts)
                
                if not content.strip():
                    continue
                
                metadata = {
                    "source": str(file_path),
                    "sheet": sheet_name,
                    "row": idx,
                    "headers": headers,
                    "data": {str(k): str(v) if pd.notna(v) else "" for k, v in row_dict.items()},
                    "type": "excel_row"
                }
                
                doc = Document(page_content=content, metadata=metadata)
                documents.append(doc)
        
        return documents
    
    def parse_csv(self, file_path: str) -> List[Document]:
        documents = []
        df = pd.read_csv(file_path, encoding='utf-8')
        
        if df.empty:
            return documents
        
        headers = df.columns.tolist()
        
        for idx, row in df.iterrows():
            row_dict = row.to_dict()
            
            content_parts = []
            for col in headers:
                value = row_dict.get(col, '')
                if pd.notna(value) and str(value).strip():
                    content_parts.append(f"{col}: {value}")
            
            content = "，".join(content_parts)
            
            if not content.strip():
                continue
            
            metadata = {
                "source": str(file_path),
                "row": idx,
                "headers": headers,
                "data": {str(k): str(v) if pd.notna(v) else "" for k, v in row_dict.items()},
                "type": "csv_row"
            }
            
            doc = Document(page_content=content, metadata=metadata)
            documents.append(doc)
        
        return documents
    
    def parse_word_tables(self, file_path: str) -> List[Document]:
        from docx import Document as DocxDocument
        
        documents = []
        doc = DocxDocument(file_path)
        
        for table_idx, table in enumerate(doc.tables):
            if len(table.rows) < 2:
                continue
            
            headers = []
            try:
                first_row = table.rows[0]
                headers = [cell.text.strip() for cell in first_row.cells]
            except:
                headers = [f"列{i}" for i in range(len(table.rows[0].cells))]
            
            for row_idx in range(1, len(table.rows)):
                row = table.rows[row_idx]
                row_data = {}
                
                for cell_idx, cell in enumerate(row.cells):
                    header = headers[cell_idx] if cell_idx < len(headers) else f"列{cell_idx}"
                    row_data[header] = cell.text.strip()
                
                content_parts = []
                for header, value in row_data.items():
                    if value:
                        content_parts.append(f"{header}: {value}")
                
                content = "，".join(content_parts)
                
                if not content.strip():
                    continue
                
                metadata = {
                    "source": str(file_path),
                    "table_index": table_idx,
                    "row": row_idx,
                    "headers": headers,
                    "data": row_data,
                    "type": "word_table_row"
                }
                
                doc = Document(page_content=content, metadata=metadata)
                documents.append(doc)
        
        return documents
    
    def parse_pdf_tables(self, file_path: str) -> List[Document]:
        import pdfplumber
        
        documents = []
        
        with pdfplumber.open(file_path) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                
                for table_idx, table in enumerate(tables):
                    if not table or len(table) < 2:
                        continue
                    
                    headers = [str(cell).strip() if cell else f"列{i}" 
                              for i, cell in enumerate(table[0])]
                    
                    for row_idx in range(1, len(table)):
                        row = table[row_idx]
                        if not any(row):
                            continue
                        
                        row_data = {}
                        for cell_idx, cell in enumerate(row):
                            header = headers[cell_idx] if cell_idx < len(headers) else f"列{cell_idx}"
                            row_data[header] = str(cell).strip() if cell else ""
                        
                        content_parts = []
                        for header, value in row_data.items():
                            if value:
                                content_parts.append(f"{header}: {value}")
                        
                        content = "，".join(content_parts)
                        
                        if not content.strip():
                            continue
                        
                        metadata = {
                            "source": str(file_path),
                            "page": page_idx,
                            "table_index": table_idx,
                            "row": row_idx,
                            "headers": headers,
                            "data": row_data,
                            "type": "pdf_table_row"
                        }
                        
                        doc = Document(page_content=content, metadata=metadata)
                        documents.append(doc)
        
        return documents
    
    def parse_form_contract(self, file_path: str) -> List[Document]:
        import pdfplumber
        from docx import Document as DocxDocument
        
        documents = []
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.pdf':
            with pdfplumber.open(file_path) as pdf:
                for page_idx, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if not text:
                        continue
                    
                    lines = text.split('\n')
                    fields = {}
                    
                    for line in lines:
                        line = line.strip()
                        if ':' in line:
                            key, value = line.split(':', 1)
                            fields[key.strip()] = value.strip()
                        elif '：' in line:
                            key, value = line.split('：', 1)
                            fields[key.strip()] = value.strip()
                    
                    if fields:
                        content = "\n".join([f"{k}: {v}" for k, v in fields.items()])
                        
                        metadata = {
                            "source": str(file_path),
                            "page": page_idx,
                            "fields": fields,
                            "type": "form_contract"
                        }
                        
                        doc = Document(page_content=content, metadata=metadata)
                        documents.append(doc)
        
        elif file_ext == '.docx':
            doc = DocxDocument(file_path)
            fields = {}
            
            for para in doc.paragraphs:
                text = para.text.strip()
                if ':' in text:
                    key, value = text.split(':', 1)
                    fields[key.strip()] = value.strip()
                elif '：' in text:
                    key, value = text.split('：', 1)
                    fields[key.strip()] = value.strip()
            
            if fields:
                content = "\n".join([f"{k}: {v}" for k, v in fields.items()])
                
                metadata = {
                    "source": str(file_path),
                    "fields": fields,
                    "type": "form_contract"
                }
                
                doc = Document(page_content=content, metadata=metadata)
                documents.append(doc)
        
        return documents
    
    def parse_file(self, file_path: str) -> List[Document]:
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext in ['.xlsx', '.xls']:
            return self.parse_excel(file_path)
        elif file_ext == '.csv':
            return self.parse_csv(file_path)
        elif file_ext == '.docx':
            docs = self.parse_word_tables(file_path)
            form_docs = self.parse_form_contract(file_path)
            return docs + form_docs
        elif file_ext == '.pdf':
            table_docs = self.parse_pdf_tables(file_path)
            form_docs = self.parse_form_contract(file_path)
            return table_docs + form_docs
        else:
            return []


if __name__ == "__main__":
    print("结构化文档解析器")
    print("支持：Excel, CSV, Word 表格，PDF 表格，表单/合同")
