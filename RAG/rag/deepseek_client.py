import json
import urllib.error
import urllib.request
from pathlib import Path

from rag.config import load_model_config


class DeepSeekClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        config_path: str | Path = "config.json",
    ) -> None:
        config = load_model_config(config_path)
        self.api_key = api_key or config.api_key
        self.base_url = (base_url or config.base_url).rstrip("/")
        self.model = model or config.model
        if not self.api_key:
            raise RuntimeError("缺少 DeepSeek API Key。请复制 config.example.json 为 config.json 并填入 api_key。")

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 800) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "max_tokens": max_tokens,
            "thinking": {"type": "disabled"},
        }
        request = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"DeepSeek API 返回错误 {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"无法连接 DeepSeek API: {exc.reason}") from exc

        return payload["choices"][0]["message"]["content"]
