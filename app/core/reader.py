"""
reader.py — 本地安全讀取參考資料（PDF、TXT、DOCX）模組
遵循 S.O.L.I.D. 原則，提供可擴充的讀取器設計。
"""
import os
import re
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path


class BaseReader(ABC):
    """文件讀取器基底類別 (Open/Closed Principle)"""
    
    @abstractmethod
    def read(self, path: str) -> str:
        """讀取給定路徑的檔案，回傳純文字字串"""
        pass


class TxtReader(BaseReader):
    """TXT/MD 檔案讀取器"""
    
    def read(self, path: str) -> str:
        with open(path, "r", encoding="utf-8-sig") as f:
            return f.read().strip()


class PdfReader(BaseReader):
    """PDF 檔案讀取器"""
    
    def read(self, path: str) -> str:
        import fitz  # PyMuPDF
        
        doc = fitz.open(path)
        all_lines = []
        for page in doc:
            text = page.get_text()
            for line in text.splitlines():
                line = line.strip()
                if not line or line.isdigit():
                    continue
                all_lines.append(line)
        doc.close()

        # 去除連續重複行（處理頁首頁尾）
        deduped = []
        seen_recently: list[str] = []
        for line in all_lines:
            if line not in seen_recently:
                deduped.append(line)
            seen_recently.append(line)
            if len(seen_recently) > 10:
                seen_recently.pop(0)

        return "\n".join(deduped)


class DocxReader(BaseReader):
    """DOCX 檔案讀取器"""
    
    def read(self, path: str) -> str:
        try:
            # 使用 python-docx 解析更為精準
            import docx
            doc = docx.Document(path)
            return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        except ImportError:
            # 若無 python-docx，退回使用 zipfile (相容性)
            with zipfile.ZipFile(path) as z:
                with z.open("word/document.xml") as f:
                    xml = f.read().decode("utf-8")
            text = re.sub(r"<[^>]+>", " ", xml)
            text = re.sub(r"\s+", " ", text).strip()
            return text


class DocumentReaderFactory:
    """根據副檔名取得對應讀取器的工廠"""
    
    _readers = {
        ".txt": TxtReader(),
        ".md": TxtReader(),
        ".pdf": PdfReader(),
        ".docx": DocxReader(),
    }
    
    @classmethod
    def get_reader(cls, ext: str) -> BaseReader:
        return cls._readers.get(ext.lower())


def read_reference_files(file_paths: list[str]) -> str:
    """
    讀取多個參考資料並合併為純文字。
    
    :param file_paths: 檔案路徑列表
    :return: 合併後的純文字字串
    """
    texts = []
    for path in file_paths:
        ext = Path(path).suffix.lower()
        filename = os.path.basename(path)
        
        reader = DocumentReaderFactory.get_reader(ext)
        if not reader:
            continue
            
        try:
            text = reader.read(path)
            if text:
                texts.append(f"=== {filename} ===\n{text}")
            else:
                texts.append(f"=== {filename}（內容為空）===")
        except Exception as e:
            texts.append(f"=== {filename} 讀取失敗：{e} ===")

    return "\n\n".join(texts)
