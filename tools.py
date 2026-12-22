"""검색·문서 조회 도구. 모두 무료이고 키가 필요 없어요.

- 성공한 결과만 메모리에 캐싱하고, 실패는 캐싱하지 않아요.
- 요청마다 타임아웃과 재시도 횟수를 제한해요.
- 실패해도 예외 대신 안내 문장을 돌려줘서 에이전트가 다른 방법을 고를 수 있어요.
"""
import re
import time

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from markdownify import markdownify
from smolagents import Tool

# 위키백과는 이름을 밝히지 않은 프로그램을 403 으로 막아서, 요청에 이름을 붙인다.
HEADERS = {"User-Agent": "agents-course-student-project/1.0 (educational; python-requests)"}
TIMEOUT = 10  # 초
ATTEMPTS = 2  # 첫 시도 + 재시도 1번
WIKI_API = "https://en.wikipedia.org/w/api.php"
MIN_WIKI_RESULTS = 3  # 이보다 적으면 웹 검색으로 보충

_cache: dict[tuple, str] = {}


def _get(url: str, params: dict | None = None) -> requests.Response:
    """타임아웃·재시도 제한이 있는 GET. 404 같은 확정 오류는 재시도하지 않는다."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r
            error = requests.HTTPError(f"HTTP {r.status_code}")
        except (requests.Timeout, requests.ConnectionError) as e:
            error = e
        if attempt < ATTEMPTS:
            time.sleep(1.5)
    raise error


def _wiki(query: str) -> list[str]:
    r = _get(WIKI_API, {
        "action": "query", "format": "json", "formatversion": 2,
        "generator": "search", "gsrsearch": query, "gsrlimit": 6,
        "prop": "extracts|info", "inprop": "url",
        "exintro": 1, "explaintext": 1, "exlimit": "max", "exchars": 500,
    })
    pages = sorted(r.json().get("query", {}).get("pages", []), key=lambda p: p["index"])
    return [f"[{p['title']}]({p['fullurl']})\n{(p.get('extract') or '').strip()}" for p in pages]


def _web(query: str) -> list[str]:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            found = DDGS(timeout=TIMEOUT).text(query, max_results=8)
            # 검색 엔진 내부 주소(/go/...)처럼 열 수 없는 링크는 버린다.
            found = [x for x in found if x["href"].startswith("http")]
            if not found:
                raise LookupError("no usable results")
            return [f"[{x['title']}]({x['href']})\n{x['body']}" for x in found]
        except Exception as e:  # ddgs 는 결과가 없을 때도 예외를 던진다
            error = e
            if attempt < ATTEMPTS:
                time.sleep(1)
    raise error


class WikipediaSearchWithFallback(Tool):
    name = "wikipedia_search"
    description = (
        "Searches English Wikipedia (official API) and returns titles, summaries and page URLs. "
        "If Wikipedia has too few results, web search results are added. Use short keyword queries "
        "in English, then open a promising URL with visit_webpage to read the details."
    )
    inputs = {"query": {"type": "string", "description": "Short keyword query, in English."}}
    output_type = "string"

    def forward(self, query: str) -> str:
        key = ("wiki", query.strip().lower())
        if key in _cache:
            return _cache[key]
        parts, failed = [], False
        try:
            wiki = _wiki(query)
        except Exception as e:
            wiki, failed = [], True
            parts.append(f"(Wikipedia search failed: {type(e).__name__})")
        if wiki:
            parts.append("## Wikipedia\n\n" + "\n\n".join(wiki))
        if len(wiki) < MIN_WIKI_RESULTS:
            try:
                parts.append("## Web\n\n" + "\n\n".join(_web(query)))
            except Exception as e:
                failed = True
                parts.append(f"(Web search failed: {type(e).__name__})")
        out = "\n\n".join(parts) + ("" if wiki else "\n\nTry a shorter or different query.")
        if not failed:
            _cache[key] = out
        return out


class LimitedWebSearch(Tool):
    name = "web_search"
    description = (
        "Searches the general web (DuckDuckGo library). Less reliable than wikipedia_search; use it when "
        "Wikipedia does not cover the topic or to cross-check a fact with another source."
    )
    inputs = {"query": {"type": "string", "description": "The search query."}}
    output_type = "string"

    def forward(self, query: str) -> str:
        key = ("web", query.strip().lower())
        if key not in _cache:
            try:
                _cache[key] = "## Web\n\n" + "\n\n".join(_web(query))
            except Exception as e:
                return f"Web search failed ({type(e).__name__}). Try wikipedia_search or another query."
        return _cache[key]


class ReadWebpage(Tool):
    name = "visit_webpage"
    description = (
        "Reads a webpage as markdown, 30000 characters at a time. If the text says it continues, call again "
        "with the given start value. With find, returns only the passages around that word."
    )
    inputs = {
        "url": {"type": "string", "description": "The page URL."},
        "start": {"type": "integer", "description": "Character offset to start from.", "nullable": True},
        "find": {"type": "string", "description": "Return only passages containing this text.", "nullable": True},
    }
    output_type = "string"
    PAGE = 30000

    def forward(self, url: str, start: int | None = 0, find: str | None = None) -> str:
        key = ("page", url)
        if key not in _cache:
            try:
                r = _get(url)
            except Exception as e:
                return f"Could not read the page ({type(e).__name__}: {str(e)[:150]}). Try another source."
            kind = r.headers.get("Content-Type", "")
            if "html" not in kind and "text" not in kind and "json" not in kind:
                return f"Not a readable text page (Content-Type: {kind}). Try another source."
            if "html" in kind:
                soup = BeautifulSoup(r.content, "html.parser")
                for tag in soup.select("script, style, nav, footer, .navbox, .mw-editsection, .reflist, sup.reference"):
                    tag.decompose()
                body = soup.select_one("#mw-content-text") or soup.body or soup
                text = markdownify(str(body), strip=["img"])
                # 위키백과 내부 링크의 긴 주소는 글자 수만 차지해서 글자만 남긴다.
                text = re.sub(r"\[([^\[\]]*)\]\((?:(?:https?://[a-z.]*wikipedia\.org)?/(?:wiki|w)/|#)[^()\s]*(?:\([^()]*\)[^()\s]*)*(?:\s+\"[^\"]*\")?\)", r"\1", text)
            else:
                text = r.text
            _cache[key] = re.sub(r"\n\s*\n+", "\n\n", text).strip()
        text = _cache[key]
        if find:
            hits, last = [], -1
            for m in re.finditer(re.escape(find), text, re.IGNORECASE):
                if m.start() > last:
                    last = m.start() + 1500
                    hits.append(text[max(0, m.start() - 500):last])
                if len(hits) == 8:
                    break
            return "\n\n[...]\n\n".join(hits) if hits else f"'{find}' is not on this page ({len(text)} characters)."
        start = max(0, start or 0)
        end = start + self.PAGE
        more = f"\n\n[Page continues: {len(text)} characters in total. Use start={end}.]" if end < len(text) else ""
        return text[start:end] + more
