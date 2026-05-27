"""
test_llm_client.py — 測試 LLM Client 邏輯
"""
import pytest
from unittest.mock import patch, MagicMock
from app.api.llm_client import LLMClient

@patch("app.api.llm_client.OpenAI")
def test_fetch_models(mock_openai):
    # 設定 Mock
    mock_client = MagicMock()
    mock_model1 = MagicMock()
    mock_model1.id = "qwen-3"
    mock_model2 = MagicMock()
    mock_model2.id = "llama-3"
    mock_client.models.list.return_value.data = [mock_model1, mock_model2]
    mock_openai.return_value = mock_client

    client = LLMClient("http://fake")
    models = client.fetch_models()
    
    assert models == ["llama-3", "qwen-3"] # 確認排序
    mock_client.models.list.assert_called_once()

@patch("app.api.llm_client.OpenAI")
def test_call_model_success_with_thinking_disabled(mock_openai):
    mock_client = MagicMock()
    # 第一種停用思考模式成功
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "mocked response"
    mock_client.chat.completions.create.return_value = mock_response
    mock_openai.return_value = mock_client
    
    client = LLMClient("http://fake")
    res = client.call_model("my-model", "sys", "user")
    
    assert res == "mocked response"
    # 確認 extra_body 有正確傳入
    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert "extra_body" in kwargs
    assert "chat_template_kwargs" in kwargs["extra_body"]

@patch("app.api.llm_client.OpenAI")
def test_call_model_fallback(mock_openai):
    mock_client = MagicMock()
    
    # 模擬嘗試 extra_body 兩次皆失敗，第三次標準呼叫成功
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "standard fallback response"
    mock_client.chat.completions.create.side_effect = [
        Exception("error 1"),
        Exception("error 2"),
        mock_response
    ]
    mock_openai.return_value = mock_client
    
    client = LLMClient("http://fake")
    res = client.call_model("my-model", "sys", "user")
    
    assert res == "standard fallback response"
    assert mock_client.chat.completions.create.call_count == 3
