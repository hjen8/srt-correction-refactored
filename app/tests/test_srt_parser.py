"""
test_srt_parser.py — 測試 SRT 解析與合併邏輯
"""
from app.core.srt_parser import (
    parse_blocks,
    split_chunks,
    strip_markdown_fence,
    extract_text_only,
    reassemble_srt
)

def test_parse_blocks():
    srt_text = "1\n00:00:01 --> 00:00:02\nHello\n\n2\n00:00:02 --> 00:00:03\nWorld"
    blocks = parse_blocks(srt_text)
    assert len(blocks) == 2
    assert blocks[0] == "1\n00:00:01 --> 00:00:02\nHello"
    assert blocks[1] == "2\n00:00:02 --> 00:00:03\nWorld"

def test_split_chunks():
    blocks = ["A", "B", "C", "D", "E"]
    chunks = split_chunks(blocks, 2)
    assert len(chunks) == 3
    assert chunks[0] == ["A", "B"]
    assert chunks[1] == ["C", "D"]
    assert chunks[2] == ["E"]

def test_strip_markdown_fence():
    text = "```\n[1]\nHello\n```"
    assert strip_markdown_fence(text) == "[1]\nHello"
    
    text2 = "```markdown\n[1]\nHello\n```"
    assert strip_markdown_fence(text2) == "[1]\nHello"
    
    text3 = "[1]\nHello"
    assert strip_markdown_fence(text3) == "[1]\nHello"

def test_extract_text_only():
    blocks = [
        "1\n00:00:01,000 --> 00:00:02,000\nHello world",
        "2\n00:00:02,000 --> 00:00:03,000\nTesting"
    ]
    text, timestamp_map = extract_text_only(blocks)
    
    assert "00:00:01,000" not in text
    assert "[1]\nHello world" in text
    assert "[2]\nTesting" in text
    
    assert timestamp_map["1"] == "00:00:01,000 --> 00:00:02,000"
    assert timestamp_map["2"] == "00:00:02,000 --> 00:00:03,000"

def test_reassemble_srt():
    original_blocks = [
        "1\n00:00:01,000 --> 00:00:02,000\nHello world",
        "2\n00:00:02,000 --> 00:00:03,000\nTesting"
    ]
    timestamp_map = {
        "1": "00:00:01,000 --> 00:00:02,000",
        "2": "00:00:02,000 --> 00:00:03,000"
    }
    corrected_text = "[1]\nHello World Corrected\n\n[2]\nTesting Corrected"
    
    result = reassemble_srt(original_blocks, corrected_text, timestamp_map)
    assert len(result) == 2
    assert result[0] == "1\n00:00:01,000 --> 00:00:02,000\nHello World Corrected"
    assert result[1] == "2\n00:00:02,000 --> 00:00:03,000\nTesting Corrected"

def test_reassemble_srt_missing_block():
    """測試若模型漏掉某個序號，原區塊應該被保留"""
    original_blocks = [
        "1\n00:00:01,000 --> 00:00:02,000\nHello world",
        "2\n00:00:02,000 --> 00:00:03,000\nTesting"
    ]
    timestamp_map = {
        "1": "00:00:01,000 --> 00:00:02,000",
        "2": "00:00:02,000 --> 00:00:03,000"
    }
    corrected_text = "[2]\nTesting Corrected" # 漏掉 1
    
    result = reassemble_srt(original_blocks, corrected_text, timestamp_map)
    assert len(result) == 2
    assert result[0] == "1\n00:00:01,000 --> 00:00:02,000\nHello world" # 原樣保留
    assert result[1] == "2\n00:00:02,000 --> 00:00:03,000\nTesting Corrected"
