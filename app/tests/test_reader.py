"""
test_reader.py — 測試文件讀取模組
"""
import os
import pytest
from app.core.reader import DocumentReaderFactory, TxtReader, read_reference_files

def test_txt_reader_factory():
    """測試工廠能否正確返回 txt 讀取器"""
    reader = DocumentReaderFactory.get_reader(".txt")
    assert isinstance(reader, TxtReader)

def test_txt_reader(tmp_path):
    """測試純文字讀取"""
    test_file = tmp_path / "test.txt"
    test_file.write_text("Hello\nWorld\n", encoding="utf-8-sig")
    
    reader = DocumentReaderFactory.get_reader(".txt")
    content = reader.read(str(test_file))
    assert content == "Hello\nWorld"

def test_read_reference_files(tmp_path):
    """測試批量讀取檔案"""
    file1 = tmp_path / "test1.txt"
    file1.write_text("Context 1", encoding="utf-8")
    
    file2 = tmp_path / "test2.md"
    file2.write_text("Context 2", encoding="utf-8")
    
    result = read_reference_files([str(file1), str(file2)])
    assert "=== test1.txt ===" in result
    assert "Context 1" in result
    assert "=== test2.md ===" in result
    assert "Context 2" in result

def test_unsupported_extension():
    """測試不支援的副檔名"""
    reader = DocumentReaderFactory.get_reader(".xyz")
    assert reader is None
