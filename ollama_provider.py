"""Local Ollama chat transport."""
import json
import urllib.error
import urllib.request

from provider import APIError

BASE_URL = "http://127.0.0.1:11434"


class LocalOllama:
    def call(self, payload):
        req = urllib.request.Request(BASE_URL + "/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=360) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise APIError(f"Ollama HTTP {exc.code}: {exc.read(500).decode(errors='replace')}") from None
        except (OSError, ValueError) as exc:
            raise APIError(f"Ollama 调用失败，请检查本机 ollama serve。{exc}") from None
        if not isinstance(result, dict) or result.get("error"):
            raise APIError(f"Ollama 响应异常：{str(result)[:300]}")
        return result
