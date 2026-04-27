import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    api_key: str | None
    base_url: str
    model: str


def load_model_config(path: str | Path = "config.json") -> ModelConfig:
    config_path = Path(path)
    file_config = _read_config_file(config_path)
    deepseek = file_config.get("deepseek", {})

    api_key = deepseek.get("api_key") or os.environ.get("DEEPSEEK_API_KEY")
    base_url = deepseek.get("base_url") or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
    model = deepseek.get("model") or os.environ.get("DEEPSEEK_MODEL") or "deepseek-v4-flash"

    return ModelConfig(api_key=api_key, base_url=base_url.rstrip("/"), model=model)


def _read_config_file(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"配置文件格式错误: {path}") from exc
