from pydantic_settings import BaseSettings
from typing import Optional
from functools import lru_cache
import os

from dotenv import load_dotenv
load_dotenv(override=True)

class Settings(BaseSettings):
    # Qwen3
    QWEN_MODEL: str = os.environ.get("QWEN_MODEL", "/data/models/Qwen3-1.7B")
    QWEN_URL: str = os.environ.get("QWEN_URL", "url")
    QWEN_KEY: Optional[str] = os.environ.get("QWEN_KEY", "")
    ORG_CONFIG: dict = {
        "temperature": 0,
        "top_p":1,
        # "top_k": 20,
        "min_p": 0,
        "truncate_prompt_tokens":8192,
        "max_tokens": 4096,
        "enable_thinking": False
    }



def get_settings():
    return Settings()
