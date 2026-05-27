"""
llm_client.py — 負責與本地或遠端 LLM 溝通
封裝 OpenAI SDK 介面，並處理特定模型 (如 Qwen3) 的特殊參數。
"""
from openai import OpenAI

class LLMClient:
    def __init__(self, api_base_url: str, api_key: str = ""):
        """
        初始化 LLM 客戶端。
        
        :param api_base_url: 服務端點 (如 http://localhost:1234/v1)
        :param api_key: API 金鑰 (本地預設可不填)
        """
        self.client = OpenAI(
            base_url=api_base_url.rstrip("/"),
            api_key=api_key.strip() or "no-key",
        )

    def fetch_models(self) -> list[str]:
        """從 API 端點取得可用模型清單。"""
        try:
            models = self.client.models.list()
            return sorted([m.id for m in models.data])
        except Exception:
            return []

    def call_model(self, model: str, system_prompt: str, user_content: str, temperature: float = 0.1) -> str:
        """
        呼叫模型並回傳結果。
        自動嘗試關閉思考模式 (enable_thinking=False) 以節省時間。
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        base_params = dict(model=model, messages=messages, temperature=temperature, max_tokens=8192)

        # 依序嘗試停用思考模式
        for extra_body in [
            {"chat_template_kwargs": {"enable_thinking": False}},  # Qwen3 / LM Studio
            {"thinking": {"type": "disabled"}},                    # Anthropic
        ]:
            try:
                response = self.client.chat.completions.create(**base_params, extra_body=extra_body)
                return response.choices[0].message.content or ""
            except Exception:
                continue
                
        # 若皆失敗，使用標準呼叫
        response = self.client.chat.completions.create(**base_params)
        return response.choices[0].message.content or ""
