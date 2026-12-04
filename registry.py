"""Strict tool schemas and adapters for the local index and existing MCP server."""

import json
import re
from collections.abc import Callable
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import anyio
import snowballstemmer
from jsonschema import Draft202012Validator
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import TextContent
from rank_bm25 import BM25Okapi

from hooks import PIIDetected, post_read


ROOT = Path(__file__).parent
REFERENCE = ROOT / "icf_benchmark" / "representation_icf_reference.jsonl"
TREE = ROOT / "icf_benchmark" / "bench_data" / "icf" / "icf_tree_2026-01_ru.json"
CODE_PATTERN = r"^[bsde][0-9]{3,5}$"
CODE = re.compile(CODE_PATTERN)


class ToolRejected(ValueError):
    pass


def object_schema(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def array_schema(items, limit):
    return {"type": "array", "items": items, "maxItems": limit}


QUERY = {"type": "string", "minLength": 1, "maxLength": 180, "pattern": r"^[^\r\n@]+$"}
INDEX = {"type": "integer", "minimum": 0}
CODES = array_schema({"type": "string", "pattern": CODE_PATTERN}, 3)
ICF_REQUEST = object_schema(query=QUERY, codes=CODES)


def tokens(text):
    words = re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е"))
    return snowballstemmer.stemmer("russian").stemWords(words)


@lru_cache(maxsize=1)
def rag_index():
    # Match the benchmark's Russian stemming and BM25Okapi setup.
    if TREE.is_file():
        source = json.loads(TREE.read_text(encoding="utf-8-sig"))
        rows = source["nodes"].values()
    else:
        rows = [json.loads(line) for line in REFERENCE.read_text(encoding="utf-8").splitlines()]
    fragments = []
    for row in rows:
        code = row["code"]
        if not code or not CODE.fullmatch(code):
            continue
        fields = [row["title"], row["description"]]
        for field in ("inclusions", "synonyms", "narrower_terms", "index_terms"):
            fields.extend(row.get(field, []))
        text = ". ".join(dict.fromkeys(value.strip().rstrip(".") for value in fields if value.strip()))
        fragments.append({"fragment_id": f"icf:{code}", "code": code, "text": text})
    return fragments, BM25Okapi([tokens(row["text"]) for row in fragments])


def search_rag(queries):
    fragments, bm25 = rag_index()
    results = []
    for query in queries:
        scores = bm25.get_scores(tokens(query))
        order = sorted((i for i, score in enumerate(scores) if score > 0),
                       key=lambda i: -scores[i])[:30]
        results.append([fragments[i] for i in order])
    return results


async def call_mcp(session, name, arguments):
    reply = await session.call_tool(name, arguments)
    if reply.isError:
        raise ToolRejected("tool_error")
    result = reply.structuredContent
    # The existing FastMCP tools also support JSON in a legacy MCP text block.
    if result is None and len(reply.content) == 1 and isinstance(reply.content[0], TextContent):
        result = json.loads(reply.content[0].text)
    if not isinstance(result, dict):
        raise ToolRejected("tool_error")
    return post_read(result)


def run_mcp(operation, data):
    # The in-memory transport wraps server/client errors in an AnyIO exception group.
    error = None
    try:
        return anyio.run(operation, data)
    except* ToolRejected as rejected:
        error = rejected.exceptions[0]
        while isinstance(error, ExceptionGroup):
            error = error.exceptions[0]
    except* PIIDetected:
        error = PIIDetected("pii_detected")
    except* Exception:
        if error is None:
            error = ToolRejected("tool_error")
    raise error


async def search_icf(requests):
    from librechat.research_tools import mcp

    async def verify(session, codes):
        verified = []
        for code in codes:
            row = await call_mcp(session, "icf_lookup", {"code": code})
            if row["status"] == "verified" and row["code"] == code:
                verified.append(row)
            elif row["status"] != "not_found":
                raise ToolRejected("tool_unavailable")
        return verified

    results = []
    async with create_connected_server_and_client_session(mcp, timedelta(seconds=45)) as session:
        for request in requests:
            codes = request["codes"]
            verified = await verify(session, codes)
            # A local shortlist can also miss when lookups no longer resolve in this release.
            if not verified:
                found = await call_mcp(session, "icf_search", {"query": request["query"]})
                if found["status"] != "ok":
                    raise ToolRejected("tool_unavailable")
                fallback = list(dict.fromkeys(
                    row["code"].lower() for row in found["candidates"]
                    if CODE.fullmatch(row["code"].lower()) and row["code"].lower() not in codes
                ))[:5]
                verified = await verify(session, fallback)
            results.append(verified)
    return results


async def pubmed(queries):
    from librechat.research_tools import mcp

    async with create_connected_server_and_client_session(mcp, timedelta(seconds=40)) as session:
        results = [await call_mcp(session, "pubmed_search", {"query": query}) for query in queries]
    return results


SCHEMAS = {
    "search_rag": object_schema(queries=array_schema(QUERY, 12)),
    "search_icf_apiros": object_schema(requests=array_schema(ICF_REQUEST, 12)),
    "search_pubmed": object_schema(queries=array_schema(QUERY, 3)),
    "prescribe_treatment": object_schema(),
}


class Registry:
    def __init__(self, handlers: dict[str, Callable] | None = None, permissions_path=None):
        path = permissions_path or ROOT / "permissions.json"
        self.permissions = json.loads(Path(path).read_text(encoding="utf-8"))
        self.handlers = {
            "search_rag": search_rag,
            "search_icf_apiros": lambda requests: run_mcp(search_icf, requests),
            "search_pubmed": lambda queries: run_mcp(pubmed, queries),
        }
        self.handlers.update(handlers or {})

    def permission(self, name, arguments):
        if name not in SCHEMAS:
            raise ToolRejected("unknown_tool")
        if not Draft202012Validator(SCHEMAS[name]).is_valid(arguments):
            raise ToolRejected("invalid_arguments")
        post_read(arguments)
        if name in {"search_pubmed", "search_icf_apiros"}:
            queries = arguments.get("queries", [row["query"] for row in arguments.get("requests", [])])
            if any(not query.strip() or len(query.split()) > 22 or
                   re.search(r"https?://|\d{4,}", query, re.I) for query in queries):
                raise ToolRejected("invalid_arguments")
        right = self.permissions.get(name)
        if right not in {"allow", "ask"} or name not in self.handlers:
            raise ToolRejected("permission_denied")
        return right

    def execute(self, name, arguments, *, approved=False):
        if self.permission(name, arguments) == "ask" and not approved:
            raise ToolRejected("ask")
        return post_read(self.handlers[name](**arguments))
