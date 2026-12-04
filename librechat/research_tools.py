"""ICF and PubMed tools for the LibreChat deployment skill."""

import html
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlsplit

import anyio
import requests
from dotenv import dotenv_values
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chat_input import redact
from pipeline import MASK_LABEL

WHO_HOST = "id.who.int"
TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
PUBMED_URL = "https://pubmed.mcp.claude.com/mcp"
ICF_CODE = re.compile(r"[bsde][0-9]{3,5}(?:[.+][0-9]{1,4})?", re.IGNORECASE)
DEFAULT_RELEASE = "2026-01"
TOKEN = None
mcp = FastMCP("ICFBot Research")


class ResearchInputError(ValueError):
    pass


def private_query(query):
    if (not query.strip() or len(query) > 180 or len(query.split()) > 22
            or any(ch in query for ch in "\r\n@")
            or re.search(r"\d{4,}|\b\d{1,2}[./-]\d{1,2}\b|https?://", query, re.I)
            or MASK_LABEL.search(query) or redact(query, {}) != query.strip()):
        raise ResearchInputError("Передайте короткий запрос из общих клинических терминов без данных пациента.")
    return query.strip()


def who_settings():
    settings = dotenv_values(ROOT / ".env", encoding="utf-8-sig")
    client_id = os.getenv("WHO_ICF_CLIENT_ID") or settings.get("WHO_ICF_CLIENT_ID")
    secret = os.getenv("WHO_ICF_CLIENT_SECRET") or settings.get("WHO_ICF_CLIENT_SECRET")
    release = os.getenv("WHO_ICF_RELEASE") or settings.get("WHO_ICF_RELEASE") or DEFAULT_RELEASE
    if not client_id or not secret:
        raise ResearchInputError("Укажите WHO_ICF_CLIENT_ID и WHO_ICF_CLIENT_SECRET в корневом .env.")
    if not re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", release):
        raise ResearchInputError("Проверьте WHO_ICF_RELEASE в корневом .env. Формат: ГГГГ-ММ.")
    return (client_id, secret), release


def who_token(credentials):
    global TOKEN
    if TOKEN and TOKEN[0] == credentials and time.monotonic() < TOKEN[2]:
        return TOKEN[1]
    response = requests.post(TOKEN_URL, auth=credentials, data={
        "grant_type": "client_credentials", "scope": "icdapi_access",
    }, timeout=12, allow_redirects=False)
    response.raise_for_status()
    data = response.json()
    token = data["access_token"]
    TOKEN = credentials, token, time.monotonic() + max(0, int(data.get("expires_in", 60)) - 30)
    return token


def who_read(path, credentials, params=None):
    global TOKEN
    for _ in range(2):
        response = requests.get(f"https://{WHO_HOST}{path}", params=params, headers={
            "Authorization": "Bearer " + who_token(credentials),
            "API-Version": "v2", "Accept": "application/json", "Accept-Language": "ru",
        }, timeout=12, allow_redirects=False)
        if response.status_code != 401:
            break
        TOKEN = None
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def title_text(value):
    if isinstance(value, dict):
        value = value.get("@value", "")
    return html.unescape(re.sub(r"<[^>]*>", "", value)) if isinstance(value, str) else ""


@mcp.tool()
def icf_lookup(code: str) -> dict:
    """Verify one ICF code with WHO. Return its official title, release and entity URI."""
    code = code.strip().lower()
    if not ICF_CODE.fullmatch(code):
        return {"status": "invalid", "message": "Укажите код МКФ с префиксом b, s, d или e."}
    try:
        credentials, release = who_settings()
        base = f"/icd/release/11/{release}/icf"
        info = who_read(f"{base}/codeinfo/{quote(code, safe='')}", credentials)
        if info is None:
            return {"status": "not_found", "code": code, "release": release}
        uri = info.get("stemId") or info.get("linearizationUri")
        parsed = urlsplit(uri or "")
        if parsed.netloc != WHO_HOST or not parsed.path.startswith(base + "/"):
            return {"status": "unavailable", "message": "ВОЗ не вернула ссылку на категорию."}
        entity = who_read(parsed.path, credentials)
        title = title_text((entity or {}).get("title"))
        if not title:
            return {"status": "unavailable", "message": "ВОЗ не вернула название категории."}
        return {"status": "verified", "code": code, "title": title, "release": release, "uri": uri}
    except ResearchInputError as error:
        return {"status": "unavailable", "message": str(error)}
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return {"status": "unavailable", "message": "Не удалось проверить код через API ВОЗ."}


@mcp.tool()
def icf_search(query: str) -> dict:
    """Find ICF candidates for a short general functional term in Russian, without patient details."""
    try:
        query = private_query(query)
        credentials, release = who_settings()
        found = who_read(f"/icd/release/11/{release}/icf/search", credentials, {"q": query})
        if not isinstance(found, dict) or found.get("error"):
            return {"status": "unavailable", "message": "Поиск по справочнику ВОЗ недоступен."}
        candidates = [
            {"code": row["theCode"], "title": title_text(row.get("title")), "uri": row.get("id")}
            for row in found.get("destinationEntities", []) if ICF_CODE.fullmatch(row.get("theCode") or "")
        ]
        return {"status": "ok", "release": release, "candidates": candidates[:10]}
    except ResearchInputError as error:
        return {"status": "unavailable", "message": str(error)}
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return {"status": "unavailable", "message": "Не удалось выполнить поиск по МКФ."}


async def pubmed_call(session, tool, arguments):
    result = await session.call_tool(tool, arguments)
    if result.isError or not isinstance(result.structuredContent, dict):
        raise RuntimeError("PubMed error")
    return result.structuredContent


@mcp.tool()
async def pubmed_search(query: str) -> dict:
    """Find PubMed papers through Anthropic's connector. Send only short generic clinical terms."""
    try:
        query = private_query(query)
    except ResearchInputError as error:
        return {"status": "invalid", "message": str(error)}
    try:
        with anyio.fail_after(35):
            async with streamable_http_client(PUBMED_URL) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    found = await pubmed_call(session, "search_articles", {
                        "query": query, "max_results": 5, "sort": "relevance",
                    })
                    pmids = [str(pmid) for pmid in found.get("pmids", [])
                             if re.fullmatch(r"[0-9]{1,12}", str(pmid))]
                    if not pmids:
                        return {"status": "ok", "articles": []}
                    records = await pubmed_call(session, "get_article_metadata", {"pmids": pmids})
                    articles = []
                    for article in records.get("articles", []):
                        pmid = str(article.get("identifiers", {}).get("pmid", ""))
                        if pmid in pmids:
                            articles.append({
                                "pmid": pmid, "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                                "title": article.get("title"), "abstract": (article.get("abstract") or "")[:1600],
                            })
                    return {"status": "ok", "articles": articles}
    except Exception:
        return {"status": "unavailable", "message": "Не удалось получить результаты PubMed через Anthropic."}


def search_catalog(source: str, query: str) -> dict:
    """Run a manual search directly, using the same tools as the chat skill."""
    query = query.strip()
    if not query or len(query) > 180:
        raise ResearchInputError("Введите запрос длиной от 1 до 180 символов.")
    if source == "pubmed":
        return anyio.run(pubmed_search, query)
    if source == "icf":
        if re.fullmatch(r"[a-z][0-9.\+]+", query, re.IGNORECASE):
            return icf_lookup(query)
        return icf_search(query)
    raise ResearchInputError("Выберите МКФ или PubMed.")


if __name__ == "__main__":
    mcp.run()
