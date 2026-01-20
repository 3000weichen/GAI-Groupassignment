# server/llm_adapter.py
import requests
from typing import List, Optional

class OpenAICompatibleAdapter:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout_s: int = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def generate(self, system: str, user: str, n: int = 1, seed: Optional[int] = None) -> List[str]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "n": n,
            "temperature": 0.4,
        }
        r = requests.post(url, headers=headers, json=payload, timeout=self.timeout_s)
        r.raise_for_status()
        data = r.json()
        return [c["message"]["content"] for c in data.get("choices", [])]
