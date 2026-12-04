"""Local document review and OpenAI-compatible adapter for LibreChat."""

import hmac
import json
import os
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import anyio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api import MODELS, complete, completion_choice, configured
from chat_input import MAX_BYTES, MAX_TEXT, prepare, redact
from pipeline import MASK_LABEL
from rehab_client import TOOL_NAMES, call_rehab

ADDRESS = ("127.0.0.1", 18765)
REHAB_TOOLS = {f"{tool}_mcp_rehab" for tool in TOOL_NAMES}
RESEARCH_TOOLS = {
    "icf_lookup_mcp_clinical", "icf_search_mcp_clinical", "pubmed_search_mcp_clinical",
}
HARNESS_CARD = re.compile(r"```icfharness\n[a-f0-9]{32}\n```")


def flatten_text(content):
    if isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "text"
        and isinstance(part.get("text"), str) for part in content
    ):
        return "\n".join(part["text"] for part in content)
    return content


class Labels(dict):
    """Preserve reviewed labels and keep labels distinct across files in one message."""

    def __init__(self, key):
        super().__init__()
        self.key = key.encode()

    def setdefault(self, original, default):
        if MASK_LABEL.fullmatch(original):
            return original
        kind = default.rsplit("_", 1)[0]
        digest = hmac.digest(self.key, f"{kind}:{original.casefold()}".encode(), "sha256")
        return super().setdefault(original, f"{kind}_{int.from_bytes(digest[:6], 'big')}]")


def clean_messages(messages, key):
    if not isinstance(messages, list) or not messages:
        raise ValueError
    mapping = Labels(key)
    clean = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError
        role = message.get("role")
        content = flatten_text(message.get("content"))
        tool_calls = message.get("tool_calls") if role == "assistant" else None
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError
        if not isinstance(content, str) and not (tool_calls and content is None):
            raise ValueError
        if role == "user":
            content = redact(content, mapping)
        if role == "assistant" and isinstance(content, str):
            content = HARNESS_CARD.sub("Предыдущий прогон МКФ · Harness.", content)
        item = {"role": role, "content": content}
        if tool_calls:
            item["tool_calls"] = tool_calls
        if role == "tool":
            item["tool_call_id"] = message["tool_call_id"]
        clean.append(item)
    return clean


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_payload(self, status, body, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, payload):
        self.send_payload(status, json.dumps(payload, ensure_ascii=False).encode())

    def read_body(self, limit):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= limit:
            raise ValueError
        return self.rfile.read(length)

    def authorized(self):
        expected = "Bearer " + self.server.bridge_key
        if hmac.compare_digest(self.headers.get("Authorization", "").encode(), expected.encode()):
            return True
        self.send_json(401, {"error": {"message": "Доступ запрещён"}})
        return False

    def do_GET(self):
        if not self.authorized():
            return
        if self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [
                {"id": model, "object": "model", "owned_by": "ICFBot"} for model in MODELS
            ]})
        else:
            self.send_json(404, {"error": {"message": "Маршрут не найден"}})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path == "/harness":
            from harness_runs import RunRequestError, runs

            try:
                payload = json.loads(self.read_body(MAX_TEXT * 8))
                result = runs.request(payload)
            except RunRequestError as error:
                self.send_json(error.status, {"error": {"code": str(error)}})
            except (TypeError, ValueError):
                self.send_json(400, {"error": {"code": "invalid_request"}})
            else:
                self.send_json(200, result)
            return
        if self.path == "/rehab":
            try:
                payload = json.loads(self.read_body(4096))
                transport, tool, arguments = payload["transport"], payload["tool"], payload["arguments"]
                if transport not in ("stdio", "sse") or not isinstance(tool, str) or tool not in TOOL_NAMES:
                    raise ValueError
                if not isinstance(arguments, dict):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                self.send_json(400, {"error": {"message": "Проверьте транспорт и параметры MCP-вызова."}})
                return
            result = anyio.run(call_rehab, transport, tool, arguments)
            self.send_json(200, result)
            return
        if self.path == "/research":
            from research_tools import search_catalog

            try:
                payload = json.loads(self.read_body(2048))
                source, query = payload["source"], payload["query"]
                if not isinstance(source, str) or not isinstance(query, str):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                self.send_json(400, {"error": {"message": "Проверьте поисковый запрос."}})
                return
            try:
                result = search_catalog(source, query)
            except ValueError as error:
                self.send_json(400, {"error": {"message": str(error)}})
            else:
                self.send_json(200, result)
            return
        if self.path in {"/prepare", "/redact"}:
            try:
                if self.path == "/prepare":
                    filename = unquote(self.headers.get("X-ICFBot-Filename", ""))
                    result = prepare("", [(filename, self.read_body(MAX_BYTES))], Labels(self.server.bridge_key))
                else:
                    payload = json.loads(self.read_body(MAX_TEXT * 8))
                    result = redact(payload["text"], Labels(self.server.bridge_key))
            except Exception:
                self.send_json(400, {"error": {"message": (
                    "Проверьте формат, читаемость и размер файла (до 20 МБ) "
                    "или длину текста (до 60 000 символов)."
                )}})
            else:
                self.send_json(200, {"text": result})
            return
        if self.path != "/v1/chat/completions":
            self.send_json(404, {"error": {"message": "Маршрут не найден"}})
            return
        try:
            payload = json.loads(self.read_body(3_000_000))
            model = payload["model"]
            if model not in MODELS:
                raise ValueError
            run = self.headers.get("X-ICFBot-Harness-Run")
            if run is not None:
                self.harness_completion(payload, model, run)
                return
            messages = clean_messages(payload["messages"], self.server.bridge_key)
            tools = payload.get("tools") or []
            if not isinstance(tools, list):
                raise ValueError
            tool_names = {tool["function"]["name"] for tool in tools}
        except (ValueError, KeyError, TypeError):
            self.send_json(400, {"error": {"message": "Проверьте модель и текст сообщения."}})
            return
        if not configured(model):
            self.send_json(503, {"error": {"message": f"Добавьте ключ {MODELS[model]} в файл .env."}})
            return
        if model != "deepseek" and tool_names & REHAB_TOOLS:
            self.send_json(400, {"error": {"message": "Для навыка «Реабилитационные шкалы» выберите DeepSeek Flash."}})
            return
        if model != "deepseek" and tool_names & RESEARCH_TOOLS:
            self.send_json(400, {"error": {"message": "Для навыка «МКФ и PubMed» выберите DeepSeek Flash."}})
            return
        try:
            if model == "deepseek" and (tools or any(
                msg["role"] == "tool" or msg.get("tool_calls") for msg in messages
            )):
                choice = completion_choice(messages, model=model, tools=tools, tool_choice=payload.get("tool_choice"))
                answer = {k: v for k, v in choice["message"].items() if k in {"role", "content", "tool_calls"}}
                finish = choice.get("finish_reason") or ("tool_calls" if answer.get("tool_calls") else "stop")
            else:
                plain_messages = [
                    {"role": msg["role"], "content": msg["content"]}
                    for msg in messages if msg["role"] != "tool" and msg["content"] is not None
                ]
                answer = {"role": "assistant", "content": complete(plain_messages, model=model)}
                finish = "stop"
        except Exception:
            self.send_json(502, {"error": {"message": f"{MODELS[model]} не вернула ответ. Проверьте ключ и соединение."}})
            return

        self.send_completion(payload, model, answer, finish)

    def harness_completion(self, payload, model, run):
        from harness_runs import RunRequestError, runs

        try:
            latest = next((message for message in reversed(payload["messages"])
                           if message["role"] == "user"), None)
            runs.request({"operation": "start", "run_id": run, "model": model,
                          "owner": self.headers.get("X-ICFBot-Harness-Owner"),
                          "text": flatten_text(latest["content"]) if latest else ""})
        except RunRequestError as error:
            messages = {
                "model_unconfigured": "Добавьте ключ выбранной модели в .env.",
                "busy": "Сервис МКФ-кодирования занят. Повторите попытку.",
            }
            self.send_json(error.status, {"error": {
                "message": messages.get(str(error), "Не удалось принять сообщение для МКФ-кодирования."),
            }})
            return
        card = f"```icfharness\n{run}\n```"
        self.send_completion(payload, model, {"role": "assistant", "content": card}, "stop")

    def send_completion(self, payload, model, answer, finish):
        metadata = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": model}
        if payload.get("stream"):
            delta = answer.copy()
            if delta.get("tool_calls"):
                delta["tool_calls"] = [{**call, "index": index} for index, call in enumerate(delta["tool_calls"])]
            events = [
                {"index": 0, "delta": delta, "finish_reason": None},
                {"index": 0, "delta": {}, "finish_reason": finish},
            ]
            body = "".join("data: " + json.dumps({
                **metadata, "object": "chat.completion.chunk", "choices": [event],
            }) + "\n\n" for event in events)
            self.send_payload(200, (body + "data: [DONE]\n\n").encode(), "text/event-stream; charset=utf-8")
        else:
            self.send_json(200, {**metadata, "object": "chat.completion", "choices": [{
                "index": 0, "message": answer, "finish_reason": finish,
            }]})


if __name__ == "__main__":
    with ThreadingHTTPServer(ADDRESS, Handler) as server:
        server.bridge_key = os.environ["ICFBOT_BRIDGE_KEY"]
        server.serve_forever()
