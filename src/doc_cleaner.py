import sys
sys.path.append("..")

import re
from typing import List
from langchain_core.documents import Document


class RedHeaderDocCleaner:
    
    HEADER_PATTERNS = [
        re.compile(r'^\s*〔\d{4}〕\d+号\s*$', re.MULTILINE),
        re.compile(r'^\s*\d{4}年\d{1,2}月\d{1,2}日\s*$', re.MULTILINE),
        re.compile(r'^\s*第[一二三四五六七八九十\d]+[号份项]\s*$', re.MULTILINE),
        re.compile(r'^\s*[机密|秘密|内部|公开]+\s*$', re.MULTILINE),
        re.compile(r'^\s*〔.*〕\s*$', re.MULTILINE),
        re.compile(r'^\s*(?:退役军人事务|民政|国务院|人社|财政|卫生|教育|公安)部规章\s*$', re.MULTILINE),
        re.compile(r'^\s*(?:退役军人事务|民政|国务院|人社|财政|卫生|教育|公安)(?:部|委|局)?发布\s*$', re.MULTILINE),
        re.compile(r'^\s*X\s*$', re.MULTILINE),
    ]
    
    FOOTER_PATTERNS = [
        re.compile(r'^\s*-?\s*\d+\s*-?\s*$', re.MULTILINE),
        re.compile(r'^\s*—\s*\d+\s*—\s*$', re.MULTILINE),
        re.compile(r'^\s*第\s*\d+\s*页\s*共\s*\d+\s*页\s*$', re.MULTILINE),
        re.compile(r'^\s*\d+\s*/\s*\d+\s*$', re.MULTILINE),
        re.compile(r'^\s*第\s*\d+\s*页\s*$', re.MULTILINE),
    ]
    
    NOISE_PATTERNS = [
        re.compile(r'^\s*主题词[：:].*$', re.MULTILINE),
        re.compile(r'^\s*抄送[：:].*$', re.MULTILINE),
        re.compile(r'^\s*印发[：:].*$', re.MULTILINE),
        re.compile(r'^\s*附件[：:]\s*$', re.MULTILINE),
        re.compile(r'^\s*\.{3,}\s*$', re.MULTILINE),
        re.compile(r'^\s*_{3,}\s*$', re.MULTILINE),
        re.compile(r'^\s*\*{3,}\s*$', re.MULTILINE),
    ]
    
    RED_HEADER_PATTERN = re.compile(
        r'^(?:.*?[\n\r]*)?'
        r'\s*((?:(?:关于|国务院|省政府|市政府|县政府|区政府|退役军人事务|民政)'
        r'(?:部)?(?:办公厅)?'
        r'.*?(?:通知|决定|意见|办法|规定|条例|批复|函|通报|报告|请示|管理办法|办法))'
        r'|(?!.*\n).*?(?:管理办法|办法|规定|条例))',
        re.MULTILINE
    )
    
    DOC_NUMBER_PATTERN = re.compile(
        r'((?:民政部|退役军人事务部|国务院|国防部|财政部|人力资源社会保障部)'
        r'(?:令)?[第]?\s*\d+\s*号'
        r'|〔[^\d]*\d{4}[^\d]*〕\d+\s*号)',
        re.MULTILINE
    )
    
    DOC_NUMBER_FULL_PATTERN = re.compile(
        r'[（(](\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日[^）)]*(?:民政部|退役军人事务部)[^）)]*令?[第]?\s*(\d+)\s*号[^）)]*[）)]',
        re.MULTILINE
    )
    
    SPECIAL_CHARS_PATTERN = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')
    
    MULTIPLE_NEWLINES = re.compile(r'\n{3,}')
    MULTIPLE_SPACES = re.compile(r' {2,}')
    
    def clean(self, content: str) -> str:
        cleaned = content
        
        for pattern in self.HEADER_PATTERNS:
            cleaned = pattern.sub('', cleaned)
        
        for pattern in self.FOOTER_PATTERNS:
            cleaned = pattern.sub('', cleaned)
        
        for pattern in self.NOISE_PATTERNS:
            cleaned = pattern.sub('', cleaned)
        
        cleaned = self.SPECIAL_CHARS_PATTERN.sub('', cleaned)
        
        cleaned = self.MULTIPLE_NEWLINES.sub('\n\n', cleaned)
        cleaned = self.MULTIPLE_SPACES.sub(' ', cleaned)
        
        lines = [line.strip() for line in cleaned.split('\n') if line.strip()]
        cleaned = '\n'.join(lines)
        
        return cleaned
    
    def extract_metadata(self, content: str) -> dict:
        metadata = {}
        
        full_match = self.DOC_NUMBER_FULL_PATTERN.search(content)
        if full_match:
            metadata['doc_date'] = f"{full_match.group(1)}-{full_match.group(2).zfill(2)}-{full_match.group(3).zfill(2)}"
            metadata['doc_order'] = full_match.group(4)
        
        doc_num_match = self.DOC_NUMBER_PATTERN.search(content)
        if doc_num_match:
            metadata['doc_number'] = doc_num_match.group().strip()
        
        title_lines = []
        for line in content.split('\n'):
            if re.match(r'^.{2,30}(?:管理办法|办法|规定|条例|通知|意见|决定)$', line.strip()):
                title_lines.append(line.strip())
                break
        
        if title_lines:
            metadata['doc_title'] = title_lines[0]
        
        return metadata
    
    def clean_document(self, doc: Document) -> Document:
        cleaned_content = self.clean(doc.page_content)
        extracted_meta = self.extract_metadata(doc.page_content)
        
        new_metadata = doc.metadata.copy()
        new_metadata.update(extracted_meta)
        new_metadata['cleaned'] = True
        
        return Document(
            page_content=cleaned_content,
            metadata=new_metadata
        )
    
    def clean_documents(self, documents: List[Document]) -> List[Document]:
        return [self.clean_document(doc) for doc in documents]


if __name__ == "__main__":
    test_content = """退役军人事务部规章

X

退役军人事务部发布

- 1 -

光荣院管理办法
（2010 年 12 月 25 日民政部令第 40 号公布，2020 年 4 月 10 日退役军人事务部令第 3 号修订）

第一章 总则

第一条 为了加强光荣院管理，做好抚恤优待对象集中供养等工作...

— 2 —

主题词：退伍军人 光荣院 管理
"""
    
    cleaner = RedHeaderDocCleaner()
    
    print("=" * 60)
    print("原始内容：")
    print(test_content)
    print("=" * 60)
    
    cleaned = cleaner.clean(test_content)
    print("\n清洗后内容：")
    print(cleaned)
    print("=" * 60)
    
    metadata = cleaner.extract_metadata(test_content)
    print("\n提取的元数据：")
    for key, value in metadata.items():
        print(f"  {key}: {value}")
