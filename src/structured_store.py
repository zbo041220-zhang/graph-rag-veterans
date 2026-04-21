# -*- coding: utf-8 -*-
import sys
sys.path.append("..")

import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from contextlib import contextmanager

from config import config


class StructuredDataStore:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or str(config.STRUCTURED_DB_PATH)
        self._init_database()
    
    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()
    
    def _init_database(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS structured_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT UNIQUE NOT NULL,
                    source TEXT NOT NULL,
                    data_type TEXT NOT NULL,
                    sheet_name TEXT,
                    table_index INTEGER,
                    row_index INTEGER,
                    page_number INTEGER,
                    headers TEXT,
                    row_data TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_source 
                ON structured_data(source)
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_data_type 
                ON structured_data(data_type)
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_doc_id 
                ON structured_data(doc_id)
            ''')
    
    def _generate_doc_id(self, source: str, data_type: str, 
                         sheet: str = None, table_idx: int = None, 
                         row_idx: int = None) -> str:
        import hashlib
        key = f"{source}:{data_type}:{sheet}:{table_idx}:{row_idx}"
        return hashlib.md5(key.encode()).hexdigest()
    
    def insert_document(self, doc) -> str:
        metadata = doc.metadata
        data_type = metadata.get('type', 'unknown')
        
        doc_id = self._generate_doc_id(
            source=metadata.get('source', ''),
            data_type=data_type,
            sheet=metadata.get('sheet'),
            table_idx=metadata.get('table_index'),
            row_idx=metadata.get('row')
        )
        
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    INSERT OR REPLACE INTO structured_data 
                    (doc_id, source, data_type, sheet_name, table_index, 
                     row_index, page_number, headers, row_data)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    doc_id,
                    metadata.get('source', ''),
                    data_type,
                    metadata.get('sheet'),
                    metadata.get('table_index'),
                    metadata.get('row'),
                    metadata.get('page'),
                    json.dumps(metadata.get('headers', []), ensure_ascii=False),
                    json.dumps(metadata.get('data', {}), ensure_ascii=False)
                ))
                
                return doc_id
        except Exception as e:
            print(f"插入结构化数据失败：{e}")
            return None
    
    def insert_documents(self, documents: List) -> int:
        count = 0
        for doc in documents:
            doc_id = self.insert_document(doc)
            if doc_id:
                count += 1
        return count
    
    def query_by_keywords(self, keywords: str, limit: int = 10) -> List[Dict]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            like_patterns = [f"%{kw}%" for kw in keywords.split()]
            conditions = " OR ".join(["row_data LIKE ?"] * len(like_patterns))
            
            cursor.execute(f'''
                SELECT doc_id, source, data_type, sheet_name, 
                       table_index, row_index, page_number, 
                       headers, row_data
                FROM structured_data
                WHERE {conditions}
                LIMIT ?
            ''', like_patterns + [limit])
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    'doc_id': row['doc_id'],
                    'source': row['source'],
                    'data_type': row['data_type'],
                    'sheet_name': row['sheet_name'],
                    'table_index': row['table_index'],
                    'row_index': row['row_index'],
                    'page_number': row['page_number'],
                    'headers': json.loads(row['headers']),
                    'row_data': json.loads(row['row_data'])
                })
            
            return results
    
    def query_by_source(self, source: str) -> List[Dict]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT doc_id, source, data_type, sheet_name,
                       table_index, row_index, page_number,
                       headers, row_data
                FROM structured_data
                WHERE source = ?
                ORDER BY row_index
            ''', (source,))
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    'doc_id': row['doc_id'],
                    'source': row['source'],
                    'data_type': row['data_type'],
                    'sheet_name': row['sheet_name'],
                    'table_index': row['table_index'],
                    'row_index': row['row_index'],
                    'page_number': row['page_number'],
                    'headers': json.loads(row['headers']),
                    'row_data': json.loads(row['row_data'])
                })
            
            return results
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT doc_id, source, data_type, sheet_name,
                       table_index, row_index, page_number,
                       headers, row_data
                FROM structured_data
                WHERE doc_id = ?
            ''', (doc_id,))
            
            row = cursor.fetchone()
            if row:
                return {
                    'doc_id': row['doc_id'],
                    'source': row['source'],
                    'data_type': row['data_type'],
                    'sheet_name': row['sheet_name'],
                    'table_index': row['table_index'],
                    'row_index': row['row_index'],
                    'page_number': row['page_number'],
                    'headers': json.loads(row['headers']),
                    'row_data': json.loads(row['row_data'])
                }
            return None
    
    def get_statistics(self) -> Dict:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT COUNT(*) as count FROM structured_data')
            total_count = cursor.fetchone()['count']
            
            cursor.execute('''
                SELECT data_type, COUNT(*) as count 
                FROM structured_data 
                GROUP BY data_type
            ''')
            type_counts = {row['data_type']: row['count'] for row in cursor.fetchall()}
            
            cursor.execute('''
                SELECT source, COUNT(*) as count 
                FROM structured_data 
                GROUP BY source
            ''')
            source_counts = {row['source']: row['count'] for row in cursor.fetchall()}
            
            return {
                'total': total_count,
                'by_type': type_counts,
                'by_source': source_counts
            }
    
    def clear_all(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM structured_data')


if __name__ == "__main__":
    print("SQLite 结构化数据存储模块")
    print(f"数据库路径：config.STRUCTURED_DB_PATH")
