"""Ark Responses API transport and final-answer extraction."""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request


class APIError(RuntimeError):
    pass


def output_text(response):
    if "message" in response and "done" in response:
        if not response["done"] or response.get("done_reason") == "length":
            raise APIError("Ollama 输出未完成，请查看 raw_response.json。")
        content = response["message"].get("content")
        if not isinstance(content, str) or not content.strip():
            raise APIError("Ollama 返回了空消息。")
        return content
    if response.get("tools") or response.get("server_tool_calls") or response.get("tool_choice") not in (None, "none"):
        raise APIError("方舟报告了工具配置或调用；该响应不纳入无工具实验。")
    for item in response.get("output", []):
        if item.get("type") not in {"message", "reasoning"}:
            raise APIError(f"无工具实验收到额外输出项：{item.get('type')}")
        for part in item.get("content", []):
            if part.get("annotations") or part.get("tool_calls"):
                raise APIError("无工具实验收到外部引用标注或工具调用。")
    status = response.get("status")
    if status and status != "completed":
        raise APIError(f"响应未完成：status={status}；请查看 raw_response.json 的 incomplete_details/error。")
    if isinstance(response.get("output_text"), str) and response["output_text"].strip():
        return response["output_text"]
    parts = []
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "refusal":
                raise APIError("模型拒绝了请求；详情已保存在 raw_response.json。")
            if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
    if not parts:
        raise APIError("响应没有最终 output_text；请检查模型/协议和 raw_response.json。")
    return "\n".join(parts)


class ArkClient:
    def __init__(self, base_url, api_key, timeout=180):
        parts = urllib.parse.urlsplit(base_url)
        local = parts.hostname in ("localhost", "127.0.0.1", "::1")
        if parts.scheme != "https" and not (parts.scheme == "http" and local):
            raise ValueError("API 地址必须为 HTTPS（仅本机测试允许 HTTP）。")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("API 地址不能含凭据、查询参数或 fragment。")
        if not api_key:
            raise ValueError("尚未配置 ARK_API_KEY；请在本地 .env 填写，不要发到聊天中。")
        self.url = base_url.rstrip("/") + "/responses"
        self.api_key = api_key
        self.timeout = timeout

    def call(self, payload):
        # Ark documents "none" as the default without a tool list. Keep this wire format
        # for DeepSeek endpoints and reject attempts to supply tools or earlier sessions.
        if payload.get("tools") or payload.get("tool_choice") not in (None, "none") or payload.get("previous_response_id"):
            raise APIError("实验只允许独立、无工具的方舟请求。")
        for message in payload["input"]:
            if message.get("type", "message") != "message" or message.get("role") not in {"system", "user"}:
                raise APIError("实验输入中不能携带工具调用或工具结果。")
            for part in message["content"]:
                if part.get("type") == "input_text":
                    continue
                if part.get("type") != "input_image" or not part.get("image_url", "").startswith("data:image/"):
                    raise APIError("实验仅接受文字和本地编码的图片。")
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None  # Never forward Authorization to a different endpoint.

        request = urllib.request.Request(self.url, data=json.dumps(payload).encode(), headers={
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json", "User-Agent": "art-rag-minimal/1.0",
        }, method="POST")
        opener = urllib.request.build_opener(NoRedirect)
        for attempt in range(3):
            try:
                with opener.open(request, timeout=self.timeout) as response:
                    result = json.loads(response.read().decode())
                    if not isinstance(result, dict):
                        raise APIError("API 响应必须是 JSON 对象，请检查网关协议。")
                    return result
            except urllib.error.HTTPError as exc:
                # Retry explicit temporary server/rate-limit errors only. Network timeouts may
                # already have been billed and must not silently cause a duplicate request.
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    exc.close()
                    time.sleep(2 ** attempt)
                    continue
                raw = exc.read().decode(errors="replace")
                try:
                    body = json.loads(raw)
                    error = body.get("error", {})
                    message = str(error.get("message", raw)) if isinstance(error, dict) else str(error)
                except (json.JSONDecodeError, AttributeError):
                    message = raw
                # Error bodies from gateways can echo input. Never log image bytes or keys.
                message = message.replace(self.api_key, "[redacted]")
                message = re.sub(r"data:image/[^\s\"']+", "[image omitted]", message)[:800]
                hints = {401: "检查 API key。", 403: "检查模型权限。", 404: "检查 Base URL 与模型 ID/接入点 ID。",
                         400: "检查实际模型是否支持图片、Responses 协议或 thinking 参数。", 429: "稍后重试或检查配额。"}
                raise APIError(f"HTTP {exc.code}：{message} {hints.get(exc.code, '')}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise APIError(f"网络连接失败（{type(exc).__name__}）；未自动重试，请确认服务端状态后再运行。") from None
            except json.JSONDecodeError:
                raise APIError("API 返回的不是 JSON，请检查 Base URL 与网关协议。") from None

