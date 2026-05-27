"""
test_corrector.py — 測試 Corrector 邏輯
"""
import pytest
from unittest.mock import MagicMock
from app.core.corrector import SRTCorrector
from app.api.llm_client import LLMClient

def test_build_user_content():
    client_mock = MagicMock(spec=LLMClient)
    corrector = SRTCorrector(client_mock)
    
    content = corrector._build_user_content("text_only", "ref_text")
    assert "【參考資料】" in content
    assert "ref_text" in content
    assert "【待校正字幕】" in content
    assert "text_only" in content
    assert "/no_think" in content

def test_correct_chunk():
    client_mock = MagicMock(spec=LLMClient)
    # 模擬 LLM 回傳正確的格式
    client_mock.call_model.return_value = "[1]\nHello Corrected\n[2]\nWorld Corrected"
    
    corrector = SRTCorrector(client_mock)
    chunk_blocks = [
        "1\n00:00:01,000 --> 00:00:02,000\nHello",
        "2\n00:00:02,000 --> 00:00:03,000\nWorld"
    ]
    
    result = corrector.correct_chunk("model", chunk_blocks, "ref")
    assert len(result) == 2
    assert "Hello Corrected" in result[0]
    assert "World Corrected" in result[1]
    client_mock.call_model.assert_called_once()

def test_correct_iter_success():
    client_mock = MagicMock(spec=LLMClient)
    # 模擬 LLM 回傳
    client_mock.call_model.return_value = "[1]\nHello Corrected"
    
    corrector = SRTCorrector(client_mock)
    srt_content = "1\n00:00:01,000 --> 00:00:02,000\nHello"
    
    generator = corrector.correct_iter("model", srt_content, "ref", chunk_size=1)
    
    outputs = list(generator)
    assert len(outputs) > 0
    # 最後一次 yield 的 result 應該是校正完成的字幕字串
    last_output = outputs[-1]
    assert last_output[0] == 0.97
    assert "Hello Corrected" in last_output[2]

def test_correct_iter_validation_error():
    client_mock = MagicMock(spec=LLMClient)
    # 模擬 LLM 回傳帶有多餘換行符號的結果，導致 parse_blocks 拆分出過多字幕
    client_mock.call_model.return_value = "[1]\nHello\n\n\nCorrected\n[2]\nWorld\n\n\nCorrected"
    
    corrector = SRTCorrector(client_mock)
    srt_content = "1\n00:00:01,000 --> 00:00:02,000\nHello\n\n2\n00:00:02,000 --> 00:00:03,000\nWorld"
    
    generator = corrector.correct_iter("model", srt_content, "ref", chunk_size=2)
    
    with pytest.raises(ValueError, match="校正結果異常"):
        list(generator)
