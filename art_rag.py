"""Ark request settings used by the ArtpediaVQA inference runner."""
import os
from pathlib import Path

from dotenv import load_dotenv

from provider import ArkClient


def settings():
    load_dotenv(Path(__file__).with_name(".env"), override=False)
    return {
        "base_url": os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/"),
        "model": os.getenv("ARK_MODEL", "deepseek-v4-1-flash-261017"),
        "api_key": os.getenv("ARK_API_KEY", ""),
        "timeout": float(os.getenv("ARK_TIMEOUT", "180")),
        "disable_thinking": os.getenv("ARK_DISABLE_THINKING", "true").lower() == "true",
    }


def get_client(config):
    return ArkClient(config["base_url"], config["api_key"], config["timeout"])


def payload(config, messages, *, max_tokens=100):
    request = {
        "model": config["model"], "input": messages, "stream": False,
        "store": False, "max_output_tokens": max_tokens,
    }
    if config["disable_thinking"]:
        request.update(thinking={"type": "disabled"}, temperature=0)
    return request
